"""Retrieval quality metrics (no LLM required)."""

import os
from typing import List, Dict, Optional
from pathlib import Path
import numpy as np

from .ground_truth import RetrievalExpectation


class RetrievalMetrics:
    """Calculate retrieval-only metrics (no LLM required)."""

    @staticmethod
    def _source_matches(actual_source: str, expected_source: str) -> bool:
        """Check if actual source matches expected source (flexible matching).

        Handles both absolute and relative paths by checking if expected appears
        as a basename or path suffix in actual.

        Examples:
            _source_matches("/path/to/eks/faq.html", "eks-faq.html") -> True
            _source_matches("/path/to/eks/faq.html", "faq.html") -> True
            _source_matches("eks/faq.html", "eks-faq.html") -> True
            _source_matches("/path/to/eks/faq.html", "s3.html") -> False

        Args:
            actual_source: Full path from chunk metadata
            expected_source: Short filename from ground truth

        Returns:
            True if sources match, False otherwise
        """
        # Exact match (fast path)
        if actual_source == expected_source:
            return True

        # Check if expected is the basename
        if Path(actual_source).name == expected_source:
            return True

        # Handles: "data/raw/aws/shared/service-docs/sagemaker/faq.html"
        # matches "sagemaker/faq.html"
        if '/' in expected_source:
            if actual_source.endswith(expected_source):
                return True
            # Also check with Path normalization (handles mixed separators)
            if actual_source.endswith(expected_source.replace('/', os.sep)):
                return True

        # Check if expected (with first hyphen converted to slash) appears in actual
        # e.g., "eks-faq.html" -> "eks/faq.html" (directory structure)
        # But "eks-user-guide.pdf" keeps internal hyphens
        if '-' in expected_source:
            parts = expected_source.split('-', 1)  # Split only on first hyphen
            if len(parts) == 2:
                normalized_expected = f"{parts[0]}/{parts[1]}"
                if normalized_expected in actual_source:
                    return True

        # Check path suffix match
        if actual_source.endswith(expected_source):
            return True

        return False

    @staticmethod
    def _is_chunk_relevant(
        chunk: Dict,
        ground_truth: RetrievalExpectation
    ) -> bool:
        """Check if a chunk is relevant using multi-level OR validation.

        Uses flexible ground truth with fallback strategies:
        - Level 1: Source match (highest confidence)
        - Level 2: Keyword match (chunking-resilient)
        - Level 3: Semantic similarity (handles paraphrasing)

        Returns True if ANY level matches (OR logic).

        Args:
            chunk: Retrieved chunk with 'metadata', 'content', and optionally 'embedding'
            ground_truth: RetrievalExpectation with validation criteria

        Returns:
            True if chunk is relevant, False otherwise
        """
        # Level 1: Check source (highest confidence) - flexible matching
        actual_source = chunk['metadata']['source']
        if any(RetrievalMetrics._source_matches(actual_source, expected)
               for expected in ground_truth.expected_sources):
            return True

        # Level 2: Check keywords (chunking-resilient)
        if ground_truth.must_contain_keywords:
            text = chunk['content'].lower()
            matches = sum(
                kw.lower() in text
                for kw in ground_truth.must_contain_keywords
            )
            threshold = (
                len(ground_truth.must_contain_keywords)
                * ground_truth.keyword_match_threshold
            )
            if matches >= threshold:
                return True

        # Level 3: Check semantic similarity (handles paraphrasing)
        # Note: Requires embedding to be present in chunk
        if ground_truth.reference_chunk_text and 'embedding' in chunk:
            # TODO: Implement cosine similarity when embeddings are available
            # similarity = cosine_similarity(
            #     chunk['embedding'],
            #     embed(ground_truth.reference_chunk_text)
            # )
            # if similarity >= ground_truth.min_similarity_to_reference:
            #     return True
            pass

        return False

    @staticmethod
    def _is_chunk_relevant_with_attribution(
        chunk: Dict,
        ground_truth: RetrievalExpectation
    ) -> tuple[bool, str]:
        """Check if a chunk is relevant and return attribution.

        Uses same logic as _is_chunk_relevant() but returns attribution info
        to track HOW the chunk was marked as relevant.

        Args:
            chunk: Retrieved chunk with 'metadata', 'content', and optionally 'embedding'
            ground_truth: RetrievalExpectation with validation criteria

        Returns:
            Tuple of (is_relevant, attribution) where attribution is:
            - 'source': Matched expected source (highest confidence)
            - 'keyword': Matched keywords (medium confidence)
            - 'semantic': Matched via embedding similarity
            - 'none': Not relevant

        Example:
            >>> chunk = {'content': 'SageMaker is...', 'metadata': {'source': 'sagemaker-faq.html'}}
            >>> ground_truth = RetrievalExpectation(expected_sources=['sagemaker-faq.html'], ...)
            >>> is_relevant, attribution = _is_chunk_relevant_with_attribution(chunk, ground_truth)
            >>> # Returns: (True, 'source')
        """
        # Level 1: Check source (highest confidence) - flexible matching
        actual_source = chunk['metadata']['source']
        if any(RetrievalMetrics._source_matches(actual_source, expected)
               for expected in ground_truth.expected_sources):
            return (True, 'source')

        # Level 2: Check keywords (chunking-resilient)
        if ground_truth.must_contain_keywords:
            text = chunk['content'].lower()
            matches = sum(
                kw.lower() in text
                for kw in ground_truth.must_contain_keywords
            )
            threshold = (
                len(ground_truth.must_contain_keywords)
                * ground_truth.keyword_match_threshold
            )
            if matches >= threshold:
                return (True, 'keyword')

        # Level 3: Check semantic similarity (handles paraphrasing)
        # Note: Requires embedding to be present in chunk
        if ground_truth.reference_chunk_text and 'embedding' in chunk:
            # TODO: Implement cosine similarity when embeddings are available
            # similarity = cosine_similarity(
            #     chunk['embedding'],
            #     embed(ground_truth.reference_chunk_text)
            # )
            # if similarity >= ground_truth.min_similarity_to_reference:
            #     return (True, 'semantic')
            pass

        return (False, 'none')

    @staticmethod
    def precision_at_k(
        retrieved: List[Dict],
        ground_truth: RetrievalExpectation,
        k: int = 5
    ) -> Optional[float]:
        """**[Chunk-level]** % of top-k chunks that are relevant.

        This is a **chunk-level metric** - each individual chunk is evaluated for relevance.

        Uses flexible ground truth (sources + keywords + semantic).

        Returns:
            Precision score (0.0-1.0) for positive tests
            None for negative tests (use false_positive_rate instead)

        Note:
            Uses OR logic for multi-level validation. A chunk is relevant if it matches
            ANY of: expected source (Level 1), keywords (Level 2), or semantic similarity (Level 3).
            This provides fallback validation strategies that survive chunking parameter changes.

            Example: If 3 of 5 retrieved chunks are relevant -> precision = 0.60
        """
        # Don't compute precision for negative tests (use false_positive_rate instead)
        if ground_truth.is_negative_test:
            return None

        top_k = retrieved[:k]

        # Count relevant chunks using multi-level validation
        relevant_count = sum(
            1 for chunk in top_k
            if RetrievalMetrics._is_chunk_relevant(chunk, ground_truth)
        )

        return relevant_count / k

    @staticmethod
    def precision_at_k_with_attribution(
        retrieved: List[Dict],
        ground_truth: RetrievalExpectation,
        k: int = 5
    ) -> Optional[Dict]:
        """Precision with attribution breakdown - shows WHY chunks matched.

        Same as precision_at_k() but includes attribution tracking to show
        HOW each chunk was marked as relevant (source, keyword, or semantic match).

        Returns:
            Dictionary with precision and attribution breakdown for positive tests:
            {
                'precision': 0.80,
                'attribution': {
                    'source': 3,     # Chunks matched via source
                    'keyword': 1,    # Chunks matched via keywords
                    'semantic': 0,   # Chunks matched semantically
                    'none': 1        # Chunks not relevant
                }
            }
            None for negative tests

        Example:
            >>> result = precision_at_k_with_attribution(chunks, ground_truth, k=5)
            >>> print(f"Precision: {result['precision']}")
            >>> print(f"Source matches: {result['attribution']['source']}")
            >>> print(f"Keyword-only matches: {result['attribution']['keyword']}")
        """
        # Don't compute precision for negative tests
        if ground_truth.is_negative_test:
            return None

        top_k = retrieved[:k]

        # Count by attribution type
        attribution = {
            'source': 0,
            'keyword': 0,
            'semantic': 0,
            'none': 0
        }

        for chunk in top_k:
            _, attr = RetrievalMetrics._is_chunk_relevant_with_attribution(
                chunk, ground_truth
            )
            attribution[attr] += 1

        # Calculate precision (relevant = all except 'none')
        relevant_count = k - attribution['none']
        precision = relevant_count / k

        return {
            'precision': precision,
            'attribution': attribution
        }

    @staticmethod
    def recall_at_k(
        retrieved: List[Dict],
        ground_truth: RetrievalExpectation,
        k: int = 5
    ) -> Optional[float]:
        """**[Source-level]** % of expected source files represented in top-k chunks.

        This is a **source-level metric** - measures unique source file
        coverage, not individual chunks.

        **Important:** This measures source diversity
        (how many expected files are represented),
        not chunk quantity (how many relevant chunks were retrieved).

        **Why source-level?** Pragmatic design decision:
        - Traditional chunk-level recall requires knowing total relevant chunks in collection
        - This creates a circular dependency (need to run retrieval to know what's relevant)
        - Solution: Measure source file coverage instead (can be specified in ground truth)

        Returns:
            Recall score (0.0-1.0) for positive tests
            None for negative tests (N/A - no expected sources)

        Note:
            Multiple chunks from the same source count as 1 for coverage.

            Example: If top-5 contains chunks from 2 of 3 expected sources -> recall = 0.67
                Retrieved: ["eks-faq.html" (2 chunks), "sagemaker-guide.pdf" (1 chunk), ...]
                Expected: ["eks-faq.html", "sagemaker-guide.pdf", "lambda-docs.html"]
                Result: 2 sources found / 3 expected = 0.67
        """
        # Don't compute recall for negative tests
        if ground_truth.is_negative_test:
            return None

        top_k = retrieved[:k]

        if not ground_truth.expected_sources:
            return 1.0  # No specific expectations

        # Count how many expected sources are found (flexible matching)
        found_count = 0
        for expected in ground_truth.expected_sources:
            if any(RetrievalMetrics._source_matches(chunk['metadata']['source'], expected)
                   for chunk in top_k):
                found_count += 1

        return found_count / len(ground_truth.expected_sources)

    @staticmethod
    def reciprocal_rank(
        retrieved: List[Dict],
        ground_truth: RetrievalExpectation
    ) -> Optional[float]:
        """**[Chunk-level]** Reciprocal rank of first relevant chunk (1-based).

        Computes RR for a single query. Mean Reciprocal Rank (MRR) is computed
        by averaging RR across all queries in the storage layer (AVG(mrr)).

        Uses multi-level OR validation (same as precision@k):
        - Level 1: Source match
        - Level 2: Keyword match
        - Level 3: Semantic similarity

        Returns:
            RR score (1/rank, higher is better) for positive tests
            None for negative tests (N/A - no relevant chunks expected)

        Example:
            If first relevant chunk is at position 3 -> RR = 1/3 = 0.333
        """
        # Don't compute RR for negative tests
        if ground_truth.is_negative_test:
            return None

        for rank, chunk in enumerate(retrieved, 1):
            # Check if relevant using multi-level validation
            if RetrievalMetrics._is_chunk_relevant(chunk, ground_truth):
                return 1.0 / rank

        return 0.0  # No relevant chunks found

    @staticmethod
    def ndcg_at_k(
        retrieved: List[Dict],
        ground_truth: RetrievalExpectation,
        k: int = 5
    ) -> Optional[float]:
        """**[Chunk-level]** Normalized Discounted Cumulative Gain.

        Accounts for position: earlier results more important.
        Uses graded relevance (3 pts for source, 2 pts for keywords, 1 pt for semantic).

        Returns:
            NDCG score (0.0-1.0) for positive tests
            None for negative tests (N/A - ranking not meaningful)
        """
        # Don't compute NDCG for negative tests
        if ground_truth.is_negative_test:
            return None

        # Compute relevance scores (0-3)
        relevance_scores = []
        for chunk in retrieved[:k]:
            score = 0

            # Source match (flexible): 3 points
            actual_source = chunk['metadata']['source']
            if any(RetrievalMetrics._source_matches(actual_source, expected)
                   for expected in ground_truth.expected_sources):
                score = 3
            # Keyword match: 2 points
            elif ground_truth.must_contain_keywords:
                text = chunk['content'].lower()
                matches = sum(
                    kw.lower() in text
                    for kw in ground_truth.must_contain_keywords
                )
                threshold = (
                    len(ground_truth.must_contain_keywords)
                    * ground_truth.keyword_match_threshold
                )
                if matches >= threshold:
                    score = 2
            # Semantic similarity: 1 point (TODO: implement when embeddings available)
            # elif ground_truth.reference_chunk_text and 'embedding' in chunk:
            #     similarity = cosine_similarity(
            #         chunk['embedding'],
            #         embed(ground_truth.reference_chunk_text)
            #     )
            #     if similarity >= 0.7:  # Lower threshold than precision
            #         score = 1

            relevance_scores.append(score)

        # DCG: sum of (relevance / log2(rank+1))
        dcg = sum(
            rel / np.log2(rank + 1)
            for rank, rel in enumerate(relevance_scores, 1)
        )

        # IDCG: perfect ranking
        ideal_relevances = sorted(relevance_scores, reverse=True)
        idcg = sum(
            rel / np.log2(rank + 1)
            for rank, rel in enumerate(ideal_relevances, 1)
        )

        return dcg / idcg if idcg > 0 else 0.0

    @staticmethod
    def source_coverage(
        retrieved: List[Dict],
        ground_truth: RetrievalExpectation
    ) -> Optional[float]:
        """**[Source-level]** % of expected source files present in retrieved results.

        This is a **source-level metric** - measures unique source file coverage across
        all retrieved results passed in (no additional k-based slicing).

        **Difference from recall_at_k():**
        - `recall_at_k()`: Limited to top-k chunks only
        - `source_coverage()`: Considers all chunks in the retrieved list
        - Both measure the same thing (source file coverage), but different scope

        Returns:
            Coverage score (0.0-1.0) for positive tests
            None for negative tests (N/A - empty expected_sources is intentional)

        Example:
            If system retrieves 20 chunks total, and those 20 contain 3 of 3 expected sources
            -> coverage = 1.0 (even if only 2 sources appeared in top-5)
        """
        # Don't compute source coverage for negative tests
        if ground_truth.is_negative_test:
            return None

        if not ground_truth.expected_sources:
            return 1.0

        # Count how many expected sources are found (flexible matching)
        found_count = 0
        for expected in ground_truth.expected_sources:
            if any(RetrievalMetrics._source_matches(chunk['metadata']['source'], expected)
                   for chunk in retrieved):
                found_count += 1

        return found_count / len(ground_truth.expected_sources)

    @staticmethod
    def false_positive_rate(
        retrieved: List[Dict],
        ground_truth: RetrievalExpectation,
        similarity_threshold: float = 0.5
    ) -> float:
        """For negative tests: % of results with high similarity (false positives).

        Key insight: Vectorstores ALWAYS return k results, even for cross-cert queries.
        False positives are results with similarity >= threshold (indicating "real" matches).

        Args:
            retrieved: Retrieved chunks with 'similarity_score' or 'distance' from vectorstore
            ground_truth: Test expectations
            similarity_threshold: Score above which we consider it a "match" (default 0.5)

        Returns:
            0.0 for perfect (all results have low similarity, < threshold)
            1.0 for failure (all results have high similarity, >= threshold)
            0.0 for positive tests (N/A)

        Example:
            Query: "What is BigQuery?" with AWS filter
            Results (k=10):
              [{"source": "s3.html", "similarity": 0.12},  # Noise (OK)
               {"source": "rds.html", "similarity": 0.08},  # Noise (OK)
               ...all < 0.5]
            False Positive Rate: 0/10 = 0%

            Query: "GCP orchestration?" with AWS filter
            Results (k=10):
              [{"source": "ecs.html", "similarity": 0.65},  # FALSE POSITIVE!
               {"source": "eks.html", "similarity": 0.58},  # FALSE POSITIVE!
               ...8 more with low scores]
            False Positive Rate: 2/10 = 20%
        """
        if not ground_truth.is_negative_test:
            return 0.0  # N/A for positive tests

        if not retrieved:
            return 0.0  # Edge case: no results (shouldn't happen with k-NN)

        # Count false positives: chunks with similarity >= threshold
        false_positives = 0

        # Override default threshold if ground truth specifies max_allowed_similarity
        threshold = ground_truth.max_allowed_similarity or similarity_threshold

        for chunk in retrieved:
            # Try to get similarity score (convert from distance if needed)
            similarity = chunk.get('similarity_score')
            if similarity is None and 'distance' in chunk:
                # Convert cosine distance to similarity: similarity = 1 - (distance / 2)
                similarity = 1.0 - (chunk['distance'] / 2.0)

            if similarity is not None and similarity >= threshold:
                false_positives += 1

        return false_positives / len(retrieved) if retrieved else 0.0

    @staticmethod
    def filter_effectiveness(
        retrieved: List[Dict],
        ground_truth: RetrievalExpectation
    ) -> float:
        """Verify certification metadata filtering works correctly.

        This checks ONLY metadata filtering, not semantic similarity.

        Uses boolean certification flags (cert_SAA-C03, cert_all) to verify
        that the certification filter was applied correctly by the vectorstore.

        Returns:
            1.0 if all results match expected certification (perfect metadata filtering)
            0.0 if no results match (metadata filter not applied)
            1.0 if no certification filter specified (N/A)

        For both positive and negative tests: All results should match the filter.
        Even for negative tests, the certification filter should be applied correctly.

        Example (negative test):
            Query: "What is BigQuery?" with filter certification="SAA-C03"
            All 10 results should be AWS content (cert_SAA-C03=True or cert_all=True)
            Even though semantically they're unrelated (false positives checked separately)
        """
        if not ground_truth.expected_certification_filter:
            return 1.0  # N/A

        if not retrieved:
            return 1.0  # Edge case: no results

        # Check boolean certification flags (matches RAGEngine filter logic)
        # A chunk passes the filter if it has EITHER:
        # 1. cert_{code} = True (specific certification)
        # 2. cert_all = True (shared resource)
        cert_flag = f"cert_{ground_truth.expected_certification_filter}"

        correct = sum(
            1 for chunk in retrieved
            if chunk['metadata'].get(cert_flag) is True
            or chunk['metadata'].get('cert_all') is True
        )

        # For both positive and negative tests, we want 100% filter compliance
        return correct / len(retrieved)
