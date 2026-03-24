"""Score fusion for hybrid search: combine dense and sparse retrieval results.

Implements alpha-weighted score fusion for hybrid search. Two independent
result lists (dense = semantic similarity, sparse = keyword BM25) are
normalized to a common scale and blended with a tunable alpha parameter.

Fusion formula:
    combined_score = alpha * dense_norm + (1 - alpha) * sparse_norm

Where:
    - alpha = 1.0: pure dense (semantic) search
    - alpha = 0.0: pure sparse (keyword) search
    - alpha = 0.5: equal blend of both
    - alpha = 0.7: 70% dense + 30% sparse (common default)

Why alpha-blending instead of RRF (Reciprocal Rank Fusion)?
    RRF is rank-based (score = sum(1/(k+rank))) and has no alpha parameter.
    Alpha-blending gives transparent, tunable control over the dense/sparse
    balance, which is essential for systematic experimentation across
    different alpha values.

Why min-max normalization?
    Dense scores (cosine similarity) are typically in [0, 1], while sparse
    scores (BM25) can range from 0 to 30+. Min-max normalization maps both
    to [0, 1] so they contribute equally before alpha weighting.

Usage:
    >>> dense_results = [{"chunk_id": "a", "score": 0.95}, ...]
    >>> sparse_results = [{"chunk_id": "b", "score": 25.0}, ...]
    >>> fused = fuse_results(dense_results, sparse_results, alpha=0.7, k=10)
"""

import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


def normalize_scores(results: List[Dict]) -> List[Dict]:
    """Normalize result scores to [0, 1] using min-max scaling.

    Maps the lowest score to 0.0 and the highest to 1.0. If all scores
    are identical (or there is only one result), all scores become 1.0.

    Does not mutate the input list — returns new dicts.

    Args:
        results: List of result dicts, each with at least "chunk_id" and "score".

    Returns:
        New list of result dicts with normalized scores. Extra fields are preserved.
    """
    if not results:
        return []

    scores = [r["score"] for r in results]
    min_score = min(scores)
    max_score = max(scores)
    score_range = max_score - min_score

    normalized = []
    for r in results:
        new_r = dict(r)  # shallow copy to avoid mutating input
        if score_range > 0:
            new_r["score"] = (r["score"] - min_score) / score_range
        else:
            # All scores identical or single result: assign max (1.0)
            new_r["score"] = 1.0
        normalized.append(new_r)

    return normalized


def fuse_results(
    dense_results: List[Dict],
    sparse_results: List[Dict],
    alpha: float,
    k: int,
) -> List[Dict]:
    """Fuse dense and sparse retrieval results with alpha weighting.

    1. Normalize both result lists to [0, 1] (min-max)
    2. Build a union of all chunk IDs
    3. Compute combined score: alpha * dense + (1 - alpha) * sparse
    4. Sort by combined score descending
    5. Return top-k results

    Chunks appearing in only one list get score 0 for the missing list.

    Args:
        dense_results: Results from dense (embedding) search.
            Each dict must have "chunk_id" and "score".
        sparse_results: Results from sparse (BM25) search.
            Each dict must have "chunk_id" and "score".
        alpha: Blending weight for dense scores. Range [0, 1].
            1.0 = pure dense, 0.0 = pure sparse.
        k: Number of results to return.

    Returns:
        Top-k fused results, sorted by combined score descending.
        Each dict has "chunk_id" and "score" (in [0, 1]).
    """
    if not dense_results and not sparse_results:
        return []

    # Normalize scores to [0, 1]
    norm_dense = normalize_scores(dense_results)
    norm_sparse = normalize_scores(sparse_results)

    # Build score maps (first occurrence wins for duplicates)
    dense_map: Dict[str, float] = {}
    for r in norm_dense:
        if r["chunk_id"] not in dense_map:
            dense_map[r["chunk_id"]] = r["score"]

    sparse_map: Dict[str, float] = {}
    for r in norm_sparse:
        if r["chunk_id"] not in sparse_map:
            sparse_map[r["chunk_id"]] = r["score"]

    # Union of all chunk IDs
    all_ids = set(dense_map.keys()) | set(sparse_map.keys())

    # Compute fused scores
    fused = []
    for chunk_id in all_ids:
        dense_score = dense_map.get(chunk_id, 0.0)
        sparse_score = sparse_map.get(chunk_id, 0.0)
        combined = alpha * dense_score + (1 - alpha) * sparse_score
        fused.append({"chunk_id": chunk_id, "score": combined})

    # Sort descending by score, then by chunk_id for deterministic ordering
    fused.sort(key=lambda r: (-r["score"], r["chunk_id"]))

    return fused[:k]
