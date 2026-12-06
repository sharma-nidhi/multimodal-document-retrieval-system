"""
Embedding Encoder Module

Responsibilities:
- Load chunks from cache (922K chunks)
- Generate embeddings (nomic-embed-text via Ollama, FastText, or TF-IDF)
- Build FAISS index (dense vectors)
- Build BM25 index (sparse term vectors)
- Support GPU/CPU auto-detection with fallback
- Cache indexes for reuse
- **SMART FALLBACK** (nomic-embed-text → FastText → TF-IDF)

Models (Priority Order):
1. nomic-embed-text (Ollama): 768 dims, offline, ~500-1000ms/query (requires: ollama serve running)
2. FastText: Pre-trained word embeddings (100 dims, offline, ~100ms/query)
3. TF-IDF: Scikit-learn vectorizer (auto-dims, offline, ~10ms/query)
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import numpy as np

from src.utils.ollama_utilities import (
    verify_ollama_setup,
    call_ollama_embedding_api,
    call_ollama_embedding_batch,
    encode_text_with_fasttext,
)

logger = logging.getLogger(__name__)


class EmbeddingEncoder:
    """
    Generate embeddings and build search indexes for 922K chunks.

    Supports:
    - nomic-embed-text (Ollama, dense embeddings, 768 dims)
    - FastText (dense embeddings, 100 dims)
    - TF-IDF (sparse embeddings, auto-dims)
    - Auto fallback chain
    - Index caching for reuse
    """

    def __init__(self, config: dict, device: Optional[str] = None):
        """
        Initialize encoder with config and device detection.

        Args:
            config: Configuration dict with 'embeddings' section
            device: 'cuda', 'cpu', or None for auto-detect
        """
        self.config = config
        self.embeddings_config = config.get("embeddings", {})

        # Auto-select model if needed
        config_model = self.embeddings_config.get("model", "auto")
        if config_model == "auto" or device is None:
            self.model_name, selected_device = self.auto_select_model(config)
            self.device = selected_device
        else:
            self.model_name = config_model
            self.device = device

        self.chunks = []
        self.embeddings = None
        self.faiss_index = None
        self.bm25_index = None
        self.chunk_id_map = {}  # Maps index -> chunk_id

        logger.info(
            f"EmbeddingEncoder initialized (model: {self.model_name}, device: {self.device})"
        )

    @staticmethod
    def auto_select_model(config: dict) -> Tuple[str, str]:
        """
        Auto-detect best model based on hardware and availability.

        Smart fallback chain:
        1. Try nomic-embed-text (Ollama server, best quality, requires: ollama serve running)
        2. Try FastText (good quality, no server needed)
        3. Try TF-IDF (always available, offline)

        Returns:
            (model_choice, device): e.g., ("nomic-embed-text", "local") or ("fasttext", "cpu")
        """
        model_choice = config.get("embeddings", {}).get("model", "auto")

        # If explicitly configured, use that
        if model_choice != "auto":
            if model_choice == "nomic-embed-text":
                return "nomic-embed-text", "local"
            elif model_choice == "fasttext":
                return "fasttext", "cpu"
            elif model_choice == "tfidf":
                return "tfidf", "cpu"
            else:
                return "tfidf", "cpu"

        # Auto-detect: Try fallback chain
        logger.info("Auto-detecting best embedding model...")

        # 1. Try nomic-embed-text (Ollama server, best quality for RAG)
        logger.info("  → Checking for Ollama server (ollama serve)...")
        is_ollama_ok, ollama_msg = verify_ollama_setup()
        if is_ollama_ok:
            logger.info(
                "✅ Ollama running → Using nomic-embed-text (768 dims, 75-80% recall)"
            )
            return "nomic-embed-text", "local"
        else:
            logger.warning("⚠️  Ollama not running")

        # 2. Try FastText (good quality, no server needed)
        logger.info("  → Checking for gensim/FastText...")
        try:
            import gensim.downloader as api

            logger.info("✅ gensim available → Using FastText (100 dims, 70% recall)")
            return "fasttext", "cpu"
        except ImportError:
            logger.warning("⚠️  gensim not installed")

        # 3. Use TF-IDF (always available, offline)
        logger.info("  → Using TF-IDF fallback (auto-dims, 60% recall)")
        return "tfidf", "cpu"

    def save_indexes(self, output_dir: str, write_meta: bool = True) -> None:
        """
        Save indexes and embeddings to disk for reuse.

        Args:
            output_dir: Directory to save indexes
            write_meta: Also write index_meta.json (the model name, for older scripts)
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save embeddings
        if self.embeddings is not None:
            emb_path = output_path / "embeddings.npy"
            np.save(emb_path, self.embeddings)
            logger.info(f"Saved embeddings to {emb_path}")

        # Save FAISS index
        if self.faiss_index is not None:
            try:
                import faiss

                faiss_path = output_path / "faiss_index.bin"
                faiss.write_index(self.faiss_index, str(faiss_path))
                logger.info(f"Saved FAISS index to {faiss_path}")
            except Exception as e:
                logger.warning(f"Failed to save FAISS index: {e}")

        # Save BM25 index
        if self.bm25_index is not None:
            bm25_path = output_path / "bm25_index.pkl"
            with open(bm25_path, "wb") as f:
                pickle.dump(self.bm25_index, f)
            logger.info(f"Saved BM25 index to {bm25_path}")

        if getattr(self, "tfidf_vectorizer", None) is not None:
            with open(output_path / "tfidf_vectorizer.pkl", "wb") as f:
                pickle.dump(self.tfidf_vectorizer, f)
            logger.info("Saved TF-IDF vectorizer")

        # Query-time scripts must encode with the same model the indexes were built with
        if write_meta:
            meta = {
                "embedding_model": self.model_name,
                "embedding_dim": (
                    int(self.embeddings.shape[1])
                    if self.embeddings is not None
                    else None
                ),
            }
            with open(output_path / "index_meta.json", "w", encoding="utf-8") as f:
                json.dump(meta, f)
            logger.info(f"Saved index metadata: {meta}")

        # Save chunk ID map
        map_path = output_path / "chunk_id_map.json"
        with open(map_path, "w", encoding="utf-8") as f:
            json.dump(self.chunk_id_map, f)
        logger.info(f"Saved chunk ID map to {map_path}")

        # Save chunks (for reference)
        chunks_path = output_path / "chunks_reference.json"
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f)
        logger.info(f"Saved chunks reference to {chunks_path}")

    def load_indexes(self, output_dir: str) -> bool:
        """
        Load pre-built indexes from disk (if they exist).

        Args:
            output_dir: Directory containing saved indexes

        Returns:
            True if all indexes loaded successfully, False otherwise
        """
        output_path = Path(output_dir)

        try:
            # Load embeddings
            emb_path = output_path / "embeddings.npy"
            if emb_path.exists():
                self.embeddings = np.load(emb_path)
                logger.info(f"Loaded embeddings from {emb_path}")

            # Load FAISS index
            faiss_path = output_path / "faiss_index.bin"
            if faiss_path.exists():
                import faiss

                self.faiss_index = faiss.read_index(str(faiss_path))
                logger.info(f"Loaded FAISS index from {faiss_path}")

            # Load BM25 index
            bm25_path = output_path / "bm25_index.pkl"
            if bm25_path.exists():
                with open(bm25_path, "rb") as f:
                    self.bm25_index = pickle.load(f)
                logger.info(f"Loaded BM25 index from {bm25_path}")

            tfidf_path = output_path / "tfidf_vectorizer.pkl"
            if tfidf_path.exists():
                with open(tfidf_path, "rb") as f:
                    self.tfidf_vectorizer = pickle.load(f)
                logger.info(f"Loaded TF-IDF vectorizer from {tfidf_path}")

            meta_path = output_path / "index_meta.json"
            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    built_with = json.load(f).get("embedding_model")
                if built_with and built_with != self.model_name:
                    logger.info(
                        f"Indexes were built with {built_with}; using it for queries "
                        f"(encoder was set to {self.model_name})"
                    )
                    self.model_name = built_with

            # Load chunk ID map
            map_path = output_path / "chunk_id_map.json"
            if map_path.exists():
                with open(map_path, "r", encoding="utf-8") as f:
                    self.chunk_id_map = json.load(f)
                logger.info(f"Loaded chunk ID map from {map_path}")

            # Load chunks reference
            chunks_path = output_path / "chunks_reference.json"
            if chunks_path.exists():
                with open(chunks_path, "r", encoding="utf-8") as f:
                    self.chunks = json.load(f)
                logger.info(f"Loaded chunks reference from {chunks_path}")

            return True

        except Exception as e:
            logger.warning(f"Failed to load indexes: {e}")
            return False

    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a single query string to embedding.

        Args:
            query: Query text

        Returns:
            embedding: (embedding_dim,) array
        """
        if self.model_name == "nomic-embed-text":
            # Use centralized Ollama API function with nomic-embed-text model
            success, embedding = call_ollama_embedding_api(
                query, model="nomic-embed-text"
            )

            if success and embedding is not None:
                return embedding
            else:
                logger.warning(
                    "nomic-embed-text query encoding failed, using zero vector"
                )
                return np.zeros(768, dtype=np.float32)

        elif self.model_name == "fasttext":
            # Use centralized FastText encoding function
            success, embedding = encode_text_with_fasttext(query)

            if success and embedding is not None:
                return embedding
            else:
                logger.warning("FastText query encoding failed, falling back to TF-IDF")
                # Fallback to TF-IDF
                if hasattr(self, "tfidf_vectorizer"):
                    embedding = self.tfidf_vectorizer.transform([query]).toarray()[0]
                    return embedding.astype(np.float32)
                else:
                    raise ValueError("TF-IDF vectorizer not initialized")

        else:  # TF-IDF
            if hasattr(self, "tfidf_vectorizer"):
                embedding = self.tfidf_vectorizer.transform([query]).toarray()[0]
                return embedding.astype(np.float32)
            else:
                logger.error("TF-IDF vectorizer not available")
                raise ValueError("TF-IDF vectorizer not initialized")

    # ------------------------------------------------------------------
    # Helpers used by corpus_pipeline.py and benchmark_pipeline.py
    # ------------------------------------------------------------------

    PIPELINE_MODELS = ("nomic-embed-text", "fasttext", "tfidf")
    # Vector size of each dense model; TF-IDF is recognised by its saved vectorizer
    PIPELINE_MODEL_DIMS = {768: "nomic-embed-text", 300: "fasttext"}
    PIPELINE_ARTIFACTS = (
        "embeddings.npy",
        "faiss_index.bin",
        "bm25_index.pkl",
        "tfidf_vectorizer.pkl",
        "chunk_id_map.json",
        "chunks_reference.json",
        "index_meta.json",
    )

    @staticmethod
    def pipeline_model_available(
        model: str, allow_download: bool = False
    ) -> Tuple[bool, str]:
        """Quietly check whether a model can be used. Returns (available, reason)."""
        if model == "nomic-embed-text":
            import urllib.request

            try:
                with urllib.request.urlopen(
                    "http://localhost:11434/api/tags", timeout=3
                ) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                names = [m["name"] for m in data.get("models", [])]
            except Exception as e:
                return False, (
                    f"Ollama is not reachable ({type(e).__name__}); "
                    "start it with 'ollama serve'"
                )
            if not any("nomic-embed-text" in n for n in names):
                return False, (
                    "nomic-embed-text is not installed; "
                    "run 'ollama pull nomic-embed-text'"
                )
            return True, "ok"

        if model == "fasttext":
            try:
                import gensim.downloader as api
            except ImportError:
                return False, "gensim is not installed"
            cached = (Path(api.BASE_DIR) / "fasttext-wiki-news-subwords-300").exists()
            if not cached and not allow_download:
                return False, (
                    "FastText vectors are not cached (958 MB download); "
                    "run once with --embedding fasttext to download them"
                )
            return True, "ok"

        if model == "tfidf":
            try:
                import sklearn  # noqa: F401
            except ImportError:
                return False, "scikit-learn is not installed"
            return True, "ok"

        return False, f"unknown embedding model '{model}'"

    def _pipeline_warm_up(self) -> float:
        """Load the model once before timing, so load cost is not counted as encoding time."""
        import time

        started = time.time()
        if self.model_name == "nomic-embed-text":
            ok, vector = call_ollama_embedding_api("warm up", model=self.model_name)
            if not ok or vector is None:
                raise RuntimeError("Ollama failed to embed text")
        elif self.model_name == "fasttext":
            print("  Loading FastText vectors (slow on first use)...", flush=True)
            ok, vector = encode_text_with_fasttext("warm up")
            if not ok or vector is None:
                raise RuntimeError("FastText vectors could not be loaded")
        return time.time() - started

    def _pipeline_encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts with self.model_name. Raises RuntimeError instead of falling back."""
        import time

        model = self.model_name
        total = len(texts)
        started = time.time()
        last_print = started

        def report(done: int) -> None:
            nonlocal last_print
            if time.time() - last_print >= 10 or done == total:
                elapsed = time.time() - started
                eta = elapsed / done * (total - done)
                print(
                    f"  Encoded {done}/{total} chunks ({done / total:.0%}) "
                    f"| elapsed {elapsed:.0f}s | ETA {eta:.0f}s",
                    flush=True,
                )
                last_print = time.time()

        if model == "nomic-embed-text":
            batch_size = 32
            parts = []
            for start in range(0, total, batch_size):
                batch = [t or " " for t in texts[start : start + batch_size]]
                ok, vectors = call_ollama_embedding_batch(batch, model=model)
                if not ok:
                    # Retry one by one so a single bad input is identified
                    rows = []
                    for text in batch:
                        ok_one, vec = call_ollama_embedding_api(text, model=model)
                        if not ok_one or vec is None:
                            raise RuntimeError("Ollama failed to embed a chunk")
                        rows.append(vec)
                    vectors = np.array(rows, dtype=np.float32)
                parts.append(vectors)
                report(min(start + batch_size, total))
            return np.vstack(parts).astype(np.float32)

        if model == "fasttext":
            rows = []
            for i, text in enumerate(texts, 1):
                ok, vec = encode_text_with_fasttext(text)
                if not ok or vec is None:
                    raise RuntimeError("FastText failed to encode a chunk")
                rows.append(vec)
                report(i)
            return np.vstack(rows).astype(np.float32)

        if model == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer

            vectorizer = TfidfVectorizer(
                max_features=5000,
                stop_words="english",
                min_df=2 if total >= 50 else 1,
            )
            matrix = vectorizer.fit_transform(texts)
            self.tfidf_vectorizer = vectorizer
            # float32 before densifying keeps peak memory at one copy
            return matrix.astype(np.float32).toarray()

        raise RuntimeError(f"Unsupported embedding model '{model}'")

    def build_pipeline_indexes(self, chunks: List[Dict]) -> Dict:
        """Encode chunks with self.model_name and build FAISS + BM25 in memory.

        Strict: raises RuntimeError rather than silently switching models.
        Vectors are L2-normalised and searched with exact L2, which ranks the same
        as cosine similarity and stays compatible with HybridRetriever.
        """
        import time

        import faiss
        from rank_bm25 import BM25Okapi

        if not chunks:
            raise ValueError("No chunks to index")

        self.chunks = chunks
        self.chunk_id_map = {i: c.get("chunk_id") for i, c in enumerate(chunks)}
        texts = [c.get("text", "") for c in chunks]

        load_seconds = self._pipeline_warm_up()

        started = time.time()
        embeddings = self._pipeline_encode(texts)
        encode_seconds = time.time() - started

        embeddings /= np.maximum(
            np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12
        )
        self.embeddings = embeddings

        started = time.time()
        self.faiss_index = faiss.IndexFlatL2(embeddings.shape[1])
        self.faiss_index.add(embeddings)
        faiss_seconds = time.time() - started

        started = time.time()
        self.bm25_index = BM25Okapi([text.lower().split() for text in texts])
        bm25_seconds = time.time() - started

        return {
            "model": self.model_name,
            "n_chunks": len(chunks),
            "embedding_dim": int(embeddings.shape[1]),
            "load_seconds": round(load_seconds, 2),
            "encode_seconds": round(encode_seconds, 2),
            "time_per_chunk_ms": round(encode_seconds / len(chunks) * 1000, 3),
            "faiss_seconds": round(faiss_seconds, 2),
            "bm25_seconds": round(bm25_seconds, 2),
        }

    def save_pipeline_indexes(self, output_dir: str) -> None:
        """Save in the layout load_indexes() reads, replacing files from an earlier build."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name in self.PIPELINE_ARTIFACTS:
            (out / name).unlink(missing_ok=True)
        self.save_indexes(str(out), write_meta=False)

    @classmethod
    def build_for_pipeline(
        cls,
        chunks: List[Dict],
        requested: str = "auto",
        output_dir: Optional[str] = None,
    ) -> Tuple["EmbeddingEncoder", Dict]:
        """Build an encoder with indexes for the given chunks.

        requested='auto' tries nomic-embed-text, then FastText (only if its vectors
        are already cached), then TF-IDF. An explicit model is never replaced: if it
        is unavailable or fails, RuntimeError is raised.

        Returns (encoder, stats). stats['model'] is the model actually used.
        """
        if requested == "auto":
            candidates = []
            for model in cls.PIPELINE_MODELS:
                ok, reason = cls.pipeline_model_available(model, allow_download=False)
                if ok:
                    candidates.append(model)
                else:
                    print(f"  Skipping {model}: {reason}", flush=True)
        else:
            ok, reason = cls.pipeline_model_available(requested, allow_download=True)
            if not ok:
                raise RuntimeError(f"{requested} is not available: {reason}")
            candidates = [requested]

        for model in candidates:
            print(f"  Embedding model: {model}", flush=True)
            encoder = cls({"embeddings": {"model": model}})
            try:
                stats = encoder.build_pipeline_indexes(chunks)
            except RuntimeError as e:
                if requested != "auto":
                    raise
                print(f"  {model} failed ({e}); trying the next model", flush=True)
                continue

            stats["requested_model"] = requested
            if output_dir:
                encoder.save_pipeline_indexes(output_dir)
            return encoder, stats

        raise RuntimeError("No embedding model could be used")

    @classmethod
    def _pipeline_model_of(cls, indexes_dir: str) -> str:
        """Which model built the indexes in this folder, from the saved index itself."""
        folder = Path(indexes_dir)
        faiss_path = folder / "faiss_index.bin"
        if not faiss_path.exists():
            raise FileNotFoundError(
                f"No indexes in {indexes_dir}. Run corpus_pipeline first."
            )
        if (folder / "tfidf_vectorizer.pkl").exists():
            return "tfidf"

        import faiss

        dim = faiss.read_index(str(faiss_path)).d
        model = cls.PIPELINE_MODEL_DIMS.get(dim)
        if model is None:
            raise RuntimeError(
                f"Cannot tell which embedding model built {indexes_dir} "
                f"(vector size {dim}); rerun corpus_pipeline"
            )
        return model

    @classmethod
    def load_pipeline_encoder(cls, indexes_dir: str) -> "EmbeddingEncoder":
        """Load indexes written by build_for_pipeline, using the model they were built with."""
        model = cls._pipeline_model_of(indexes_dir)
        ok, reason = cls.pipeline_model_available(model, allow_download=True)
        if not ok:
            raise RuntimeError(
                f"Indexes were built with {model}, which is not available now: {reason}"
            )

        encoder = cls({"embeddings": {"model": model}})
        loaded = encoder.load_indexes(indexes_dir)
        if (
            not loaded
            or encoder.faiss_index is None
            or encoder.bm25_index is None
            or not encoder.chunks
        ):
            raise RuntimeError(
                f"Index files in {indexes_dir} are incomplete; rerun corpus_pipeline"
            )
        return encoder
