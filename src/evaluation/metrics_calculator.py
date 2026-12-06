"""
Metrics Calculation Utilities

Computes retrieval metrics (Recall@k, MRR, Precision@k).
"""


def recall_at_k(retrieved_chunks: list, expected_doc_id: str, k: int = 5) -> bool:
    """
    Check if expected document is in top-k retrieval results.

    Args:
        retrieved_chunks: List of chunk dicts with 'document_id' field
        expected_doc_id: Expected source document ID
        k: Top-k to check (default: 5)

    Returns:
        True if expected doc found in top-k, False otherwise
    """
    top_k_chunks = retrieved_chunks[:k]
    for chunk in top_k_chunks:
        doc_id = chunk.get("document_id", "")
        if doc_id == expected_doc_id or expected_doc_id in doc_id:
            return True
    return False


def mrr_at_k(retrieved_chunks: list, expected_doc_id: str, k: int = 5) -> float:
    """
    Calculate Mean Reciprocal Rank (MRR).

    MRR = 1 / (rank of first correct document)
    If not found in top-k, MRR = 0

    Args:
        retrieved_chunks: List of chunk dicts with 'document_id' field
        expected_doc_id: Expected source document ID
        k: Top-k to check (default: 5)

    Returns:
        MRR score (0-1)
    """
    top_k_chunks = retrieved_chunks[:k]
    for rank, chunk in enumerate(top_k_chunks, 1):
        doc_id = chunk.get("document_id", "")
        if doc_id == expected_doc_id or expected_doc_id in doc_id:
            return 1.0 / rank
    return 0.0


def precision_at_k(retrieved_chunks: list, expected_doc_id: str, k: int = 5) -> float:
    """
    Calculate Precision@k: (num relevant in top-k) / k

    Args:
        retrieved_chunks: List of chunk dicts with 'document_id' field
        expected_doc_id: Expected source document ID
        k: Top-k to check (default: 5)

    Returns:
        Precision@k score (0-1)
    """
    top_k_chunks = retrieved_chunks[:k]
    num_relevant = sum(
        1
        for chunk in top_k_chunks
        if chunk.get("document_id", "") == expected_doc_id
        or expected_doc_id in chunk.get("document_id", "")
    )
    return num_relevant / k
