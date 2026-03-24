"""Sparse vector encoders and score fusion for hybrid retrieval.

This package provides:
- BM25-based sparse vector encoding for keyword search (Qdrant sparse vectors)
- Score fusion utilities for combining dense and sparse retrieval results
"""

from .bm25 import BM25SparseEncoder
from .score_fusion import fuse_results, normalize_scores

__all__ = ["BM25SparseEncoder", "fuse_results", "normalize_scores"]
