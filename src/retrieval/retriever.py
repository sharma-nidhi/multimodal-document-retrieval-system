"""
Hybrid Retriever Module

Combines:
- Sparse retrieval (BM25) - Exact keyword matching
- Dense retrieval (FAISS) - Semantic similarity
- Fusion (Reciprocal Rank Fusion) - Combined ranking

Workflow:
1. Query encoded to vector (nomic-embed-text, FastText, or TF-IDF)
2. FAISS search → Top-100 dense matches
3. BM25 search → Top-100 sparse matches
4. RRF fusion → Combined ranking
5. Return top-5 chunks
"""

import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Hybrid retriever combining BM25 (sparse) + FAISS (dense) search.

    Implements Reciprocal Rank Fusion (RRF) to combine both signals.
    """

    def __init__(self, encoder, config: dict, indexes_dir: str):
        """
        Initialize retriever with pre-built indexes.

        Args:
            encoder: EmbeddingEncoder instance with loaded indexes
            config: Configuration dict
            indexes_dir: Directory containing FAISS/BM25 indexes
        """
        self.encoder = encoder
        self.config = config
        self.retrieval_config = config.get("retrieval", {})
        self.indexes_dir = Path(indexes_dir)

        # Callers pass a bare encoder; load the saved indexes (and their model) if it has none
        if encoder.faiss_index is None and self.indexes_dir.is_dir():
            encoder.load_indexes(str(self.indexes_dir))

        self.faiss_index = encoder.faiss_index
        self.bm25_index = encoder.bm25_index
        self.chunks = encoder.chunks
        self.chunk_id_map = encoder.chunk_id_map

        self.top_k = self.retrieval_config.get("top_k", 5)
        self.method = self.retrieval_config.get("method", "hybrid")
        self.rerank = self.retrieval_config.get("rerank", False)

        logger.info(
            f"HybridRetriever initialized (method: {self.method}, top_k: {self.top_k})"
        )

    def sparse_search(self, query: str, top_k: int = 100) -> List[Tuple[int, float]]:
        """
        BM25 sparse search - exact keyword matching.

        Args:
            query: Query text
            top_k: Number of results to return

        Returns:
            List of (chunk_index, score) tuples, sorted by score descending
        """
        if self.bm25_index is None:
            logger.warning("BM25 index not available, skipping sparse search")
            return []

        try:
            # Tokenize query
            tokens = query.lower().split()

            # Search BM25
            scores = self.bm25_index.get_scores(tokens)

            # Get top-k indices
            top_indices = np.argsort(scores)[::-1][:top_k]

            # Return (index, score) pairs
            results = [
                (int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0
            ]

            logger.debug(f"BM25 search returned {len(results)} results")
            return results

        except Exception as e:
            logger.error(f"BM25 search failed: {e}")
            return []

    def dense_search(self, query: str, top_k: int = 100) -> List[Tuple[int, float]]:
        """
        FAISS dense search - semantic similarity.

        Args:
            query: Query text
            top_k: Number of results to return

        Returns:
            List of (chunk_index, similarity_score) tuples, sorted by similarity descending
        """
        if self.faiss_index is None:
            logger.warning("FAISS index not available, skipping dense search")
            return []

        try:
            # Encode query
            query_embedding = self.encoder.encode_query(query)
            query_embedding = query_embedding.reshape(1, -1).astype(np.float32)

            # Search FAISS (returns distances, convert to similarity)
            distances, indices = self.faiss_index.search(query_embedding, top_k)

            # Convert L2 distance to similarity (normalized)
            similarities = 1.0 / (1.0 + distances[0])

            # Return (index, similarity) pairs
            # FAISS pads with -1 when fewer than top_k vectors are found
            results = [
                (int(idx), float(sim))
                for idx, sim in zip(indices[0], similarities)
                if idx >= 0
            ]

            logger.debug(f"FAISS search returned {len(results)} results")
            return results

        except Exception as e:
            logger.error(f"FAISS search failed: {e}")
            return []

    def reciprocal_rank_fusion(
        self,
        sparse_results: List[Tuple[int, float]],
        dense_results: List[Tuple[int, float]],
        k: int = 60,
    ) -> Dict[int, float]:
        """
        Fuse sparse and dense results using Reciprocal Rank Fusion (RRF).

        RRF Score = Σ 1 / (k + rank_i)

        Args:
            sparse_results: Results from BM25 search with ranks
            dense_results: Results from FAISS search with ranks
            k: RRF parameter (60 is standard)

        Returns:
            Dict of {chunk_index: fused_score}
        """
        fused_scores = {}

        # Score sparse results
        for rank, (chunk_idx, _) in enumerate(sparse_results, 1):
            fused_scores[chunk_idx] = fused_scores.get(chunk_idx, 0) + 1.0 / (k + rank)

        # Score dense results
        for rank, (chunk_idx, _) in enumerate(dense_results, 1):
            fused_scores[chunk_idx] = fused_scores.get(chunk_idx, 0) + 1.0 / (k + rank)

        return fused_scores

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Dict]:
        """
        Main retrieval method - hybrid search with RRF fusion.

        Args:
            query: User query
            top_k: Number of chunks to return (default from config)

        Returns:
            List of top-k chunk dicts with metadata
        """
        if top_k is None:
            top_k = self.top_k

        logger.info(f"Retrieving top-{top_k} chunks for query: '{query[:50]}...'")

        # Execute searches based on method
        if self.method == "hybrid":
            # Sparse search
            sparse_results = self.sparse_search(query, top_k=100)
            logger.debug(f"Sparse search: {len(sparse_results)} results")

            # Dense search
            dense_results = self.dense_search(query, top_k=100)
            logger.debug(f"Dense search: {len(dense_results)} results")

            # Fuse results
            if sparse_results or dense_results:
                fused_scores = self.reciprocal_rank_fusion(
                    sparse_results, dense_results
                )
            else:
                logger.warning("No results from either search method")
                return []

        elif self.method == "dense":
            # Dense search only
            dense_results = self.dense_search(query, top_k=top_k)
            if not dense_results:
                logger.warning("No dense results found")
                return []
            # Convert to format expected by ranking
            fused_scores = {idx: score for idx, score in dense_results}

        elif self.method == "sparse":
            # Sparse search only
            sparse_results = self.sparse_search(query, top_k=top_k)
            if not sparse_results:
                logger.warning("No sparse results found")
                return []
            # Convert to format expected by ranking
            fused_scores = {idx: score for idx, score in sparse_results}

        else:
            raise ValueError(f"Unknown retrieval method: {self.method}")

        # Sort by fused score
        sorted_indices = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)

        # Get top-k
        top_indices = sorted_indices[:top_k]

        # Retrieve full chunk objects
        retrieved_chunks = []
        for chunk_idx, score in top_indices:
            if 0 <= chunk_idx < len(self.chunks):
                chunk = self.chunks[chunk_idx].copy()
                chunk["_retrieval_score"] = float(score)
                chunk["_retrieval_rank"] = len(retrieved_chunks) + 1
                retrieved_chunks.append(chunk)
            else:
                logger.warning(f"Invalid chunk index: {chunk_idx}")

        logger.info(f"Retrieved {len(retrieved_chunks)} chunks (method: {self.method})")

        return retrieved_chunks
