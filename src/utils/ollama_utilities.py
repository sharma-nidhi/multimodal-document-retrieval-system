#!/usr/bin/env python
"""
Ollama Setup & Validation Utilities

Provides functions to verify Ollama server availability and validate embedding API format.
Used during initialization and debugging phases.
"""

import urllib.request
import json
import re
import sys
import logging
from typing import Tuple, Optional
import numpy as np

logger = logging.getLogger(__name__)


def verify_ollama_setup() -> Tuple[bool, str]:
    """
    Verify that Ollama server is running and has nomic-embed-text model available.

    Returns:
        (is_valid, message): Tuple of success flag and status message
    """
    try:
        print("🔍 Checking Ollama server on localhost:11434...")
        req = urllib.request.Request(
            "http://localhost:11434/api/tags",
            headers={"Content-Type": "application/json"},
        )
        resp = urllib.request.urlopen(req, timeout=2)
        print("✅ Ollama server is running!\n")

        data = json.loads(resp.read().decode("utf-8"))
        models = data.get("models", [])

        if not models:
            msg = "⚠️  No models found. Pull nomic-embed-text with:\n   ollama pull nomic-embed-text"
            print(msg)
            return False, msg

        print("📦 Available models:")
        for m in models:
            print(f"  - {m['name']}")

        # Check for nomic-embed-text
        has_nomic = any("nomic-embed-text" in m["name"] for m in models)
        if has_nomic:
            msg = "✅ nomic-embed-text is available!"
            print(f"\n{msg}")
            return True, msg
        else:
            msg = "⚠️  nomic-embed-text NOT found. Pull it with:\n   ollama pull nomic-embed-text"
            print(f"\n{msg}")
            return False, msg

    except Exception as e:
        msg = f"❌ Ollama not running: {e}\n\n" "Start Ollama with:\n" "   ollama serve"
        print(msg)
        return False, msg


def validate_embedding_api_format() -> Tuple[bool, dict]:
    """
    Test Ollama embedding API response format and structure.

    Returns:
        (is_valid, result_dict): Tuple of success flag and response data
    """
    try:
        test_text = "What is role-based access control?"

        print("Testing Ollama embedding API...")
        data = json.dumps({"model": "nomic-embed-text", "input": test_text})
        data = data.encode("utf-8")

        req = urllib.request.Request(
            "http://localhost:11434/api/embed",
            data=data,
            headers={"Content-Type": "application/json"},
        )

        response = urllib.request.urlopen(req, timeout=30)
        result = json.loads(response.read().decode("utf-8"))

        print("\nFull response:")
        print(json.dumps(result, indent=2)[:500])  # First 500 chars

        print("\nResponse keys:", list(result.keys()))

        if "embedding" in result:
            print(f"\n'embedding' field found: {len(result['embedding'])} dimensions")
            return True, result
        elif "embeddings" in result:
            print(f"\n'embeddings' field found: {len(result['embeddings'])} items")
            if result["embeddings"]:
                print(f"First embedding: {len(result['embeddings'][0])} dimensions")
            return True, result
        else:
            print(
                "\n❌ Unexpected response format: neither 'embedding' nor 'embeddings' field found"
            )
            return False, result

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback

        traceback.print_exc()
        return False, {}


def call_ollama_embedding_api(
    text: str, model: str = "nomic-embed-text", timeout: int = 30
) -> Tuple[bool, Optional[np.ndarray]]:
    """
    Call Ollama embedding API for a single text input.

    Centralized function for all Ollama API calls to avoid duplication.

    Args:
        text: Text to encode
        model: Ollama model name (default: nomic-embed-text)
        timeout: Request timeout in seconds

    Returns:
        (success, embedding): Tuple of (bool, embedding_array or None)
                             If success, embedding is numpy array of floats
                             If failed, embedding is None
    """
    try:
        data = json.dumps({"model": model, "input": text})
        data = data.encode("utf-8")

        req = urllib.request.Request(
            "http://localhost:11434/api/embed",
            data=data,
            headers={"Content-Type": "application/json"},
        )

        response = urllib.request.urlopen(req, timeout=timeout)
        result = json.loads(response.read().decode("utf-8"))

        # API returns 'embeddings' (plural) as a list of embeddings
        resp_embeddings = result.get("embeddings", [])

        if resp_embeddings and len(resp_embeddings) > 0:
            # Return first embedding from the list
            embedding = np.array(resp_embeddings[0], dtype=np.float32)
            return True, embedding
        else:
            logger.warning(f"No embedding returned for text, returning None")
            return False, None

    except Exception as e:
        logger.error(f"Ollama API call failed: {e}")
        return False, None


def call_ollama_embedding_batch(
    texts: list, model: str = "nomic-embed-text", timeout: int = 300
) -> Tuple[bool, Optional[np.ndarray]]:
    """Embed a list of texts in one /api/embed request. Returns (success, (n, dims) array)."""
    try:
        data = json.dumps({"model": model, "input": texts}).encode("utf-8")
        req = urllib.request.Request(
            "http://localhost:11434/api/embed",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        response = urllib.request.urlopen(req, timeout=timeout)
        result = json.loads(response.read().decode("utf-8"))
        resp_embeddings = result.get("embeddings", [])

        if len(resp_embeddings) != len(texts):
            logger.warning(
                f"Ollama returned {len(resp_embeddings)} embeddings for {len(texts)} inputs"
            )
            return False, None
        return True, np.array(resp_embeddings, dtype=np.float32)

    except Exception as e:
        logger.error(f"Ollama batch API call failed: {e}")
        return False, None


_fasttext_wv = None


def encode_text_with_fasttext(text: str) -> Tuple[bool, Optional[np.ndarray]]:
    """
    Encode text using FastText pre-trained embeddings (300 dims).

    Centralized function to avoid duplication across encoders.
    Uses gensim's fasttext-wiki-news-subwords-300 model which is the actual available FastText model.

    Args:
        text: Text to encode

    Returns:
        (success, embedding): Tuple of (bool, embedding_array or None)
                             If success, embedding is numpy array of shape (300,)
                             If failed, embedding is None
    """
    global _fasttext_wv
    try:
        if _fasttext_wv is None:
            import gensim.downloader as api

            _fasttext_wv = api.load("fasttext-wiki-news-subwords-300")
        wv = _fasttext_wv

        # Tokenize and get word vectors
        # Strip punctuation so "framework." matches the vocabulary entry "framework"
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        vectors = [wv[token] for token in tokens if token in wv]

        if vectors:
            # Average pooling over words
            embedding = np.mean(vectors, axis=0).astype(np.float32)
            return True, embedding
        else:
            # Empty text, return zero vector
            embedding = np.zeros(300, dtype=np.float32)
            return True, embedding

    except ImportError:
        logger.error("gensim not installed")
        return False, None
    except Exception as e:
        logger.error(f"FastText encoding failed: {e}")
        return False, None


if __name__ == "__main__":
    """
    CLI usage:
    - Verify setup: python -m src.utils.ollama_utilities
    - Or import functions: from src.utils.ollama_utilities import verify_ollama_setup
    """
    print("=" * 60)
    print("OLLAMA SETUP & VALIDATION UTILITIES")
    print("=" * 60)

    # Step 1: Verify setup
    setup_ok, setup_msg = verify_ollama_setup()

    if not setup_ok:
        print("\n❌ Ollama setup verification failed. Fix and try again.")
        sys.exit(1)

    # Step 2: Validate API format
    print("\n" + "=" * 60)
    api_ok, api_result = validate_embedding_api_format()

    if not api_ok:
        print("\n❌ API validation failed.")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("✅ ALL CHECKS PASSED - Ollama is ready!")
    print("=" * 60)
