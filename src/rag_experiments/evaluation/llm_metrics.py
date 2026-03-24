"""LLM quality metrics for synthesis evaluation.

This module provides comprehensive evaluation metrics for LLM-generated responses:
- Cost tracking for different LLM providers
- Similarity-based metrics (relevance, hallucination detection, attribution)
- Rule-based metrics (answer quality, conciseness, refusal)
- LLM-based metrics (faithfulness)
"""

from typing import Dict, List
import re
import numpy as np


class CostTracker:
    """Track token usage and costs for LLM API calls.

    Supports multiple providers with per-token pricing:
    - OpenAI (GPT-5, GPT-5-mini)
    - Anthropic (Claude-Haiku-4.5, Claude-Sonnet-4.5)
    - Mistral (Ministral-8B)
    - vLLM (self-hosted, zero cost)

    Example:
        >>> cost = CostTracker.calculate_cost('gpt-5-mini', 1000, 500)
        >>> print(f"Total: ${cost['total_cost']:.4f}")
        Total: $0.0013

        >>> tokens = CostTracker.estimate_tokens("Hello, world!")
        >>> print(f"Estimated tokens: {tokens}")
        Estimated tokens: 3
    """

    # Pricing per 1K tokens (as of 2025-11-04)
    PRICING = {
        'gpt-4o': {
            'prompt': 0.0025,       # $2.50 per 1M tokens
            'completion': 0.010     # $10.00 per 1M tokens
        },
        'gpt-4o-mini': {
            'prompt': 0.00015,      # $0.15 per 1M tokens
            'completion': 0.0006    # $0.60 per 1M tokens
        },
        'gpt-5-mini': {
            'prompt': 0.00025,      # $0.25 per 1M tokens
            'completion': 0.002     # $2.00 per 1M tokens
        },
        'gpt-5': {
            'prompt': 0.00125,      # $1.25 per 1M tokens
            'completion': 0.01      # $10.00 per 1M tokens
        },
        'claude-haiku-4-5': {
            'prompt': 0.001,        # $1.00 per 1M tokens
            'completion': 0.005     # $5.00 per 1M tokens
        },
        'claude-sonnet-4-5': {
            'prompt': 0.003,        # $3.00 per 1M tokens
            'completion': 0.015     # $15.00 per 1M tokens
        },
        'ministral-8b': {
            'prompt': 0.0001,       # $0.10 per 1M tokens
            'completion': 0.0001    # $0.10 per 1M tokens
        },
        'mistral-small-latest': {
            'prompt': 0.0001,      # $0.10 per 1M tokens
            'completion': 0.0003   # $0.30 per 1M tokens
        },
        'magistral-small-latest': {
            'prompt': 0.0005,      # $0.50 per 1M tokens
            'completion': 0.0015   # $1.50 per 1M tokens
        },
        'vllm': {
            'prompt': 0.0,          # Self-hosted, no API cost
            'completion': 0.0
        }
    }

    @staticmethod
    def calculate_cost(
        model_name: str,
        prompt_tokens: int,
        completion_tokens: int
    ) -> Dict[str, float]:
        """Calculate cost for an LLM API call.

        Args:
            model_name: Model identifier (e.g., 'gpt-5-mini', 'claude-haiku-4-5')
            prompt_tokens: Number of input tokens
            completion_tokens: Number of output tokens

        Returns:
            Dict with keys:
                - prompt_cost: Cost for prompt tokens
                - completion_cost: Cost for completion tokens
                - total_cost: Total cost

        Raises:
            ValueError: If model_name is not in PRICING

        Example:
            >>> CostTracker.calculate_cost('gpt-5-mini', 1000, 500)
            {'prompt_cost': 0.00025, 'completion_cost': 0.001, 'total_cost': 0.00125}
        """
        if model_name not in CostTracker.PRICING:
            raise ValueError(
                f"Unknown model: '{model_name}'. "
                f"Supported models: {', '.join(CostTracker.PRICING.keys())}"
            )

        pricing = CostTracker.PRICING[model_name]

        # Calculate costs (pricing is per 1K tokens, so divide by 1000)
        prompt_cost = (prompt_tokens * pricing['prompt']) / 1000
        completion_cost = (completion_tokens * pricing['completion']) / 1000
        total_cost = prompt_cost + completion_cost

        return {
            'prompt_cost': prompt_cost,
            'completion_cost': completion_cost,
            'total_cost': total_cost
        }

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Estimate token count for text.

        Uses simple heuristic: ~4 characters per token.
        This is an approximation; actual tokenization varies by model.

        Args:
            text: Text to estimate tokens for

        Returns:
            Estimated token count

        Example:
            >>> CostTracker.estimate_tokens("Hello world")
            3
            >>> CostTracker.estimate_tokens("a" * 400)
            100
        """
        if not text:
            return 0

        # Simple heuristic: ~4 characters per token
        # This is reasonably accurate for English text
        return len(text) // 4


class LLMMetrics:
    """Comprehensive LLM response quality evaluation.

    Provides multiple evaluation metrics:
    - Similarity-based: relevance, hallucination detection, source attribution
    - Rule-based: answer quality, conciseness, refusal quality
    - LLM-based: faithfulness (uses LlamaIndex evaluator)

    Example:
        >>> from llama_index.llms.anthropic import Anthropic
        >>> from rag_experiments.embedders import E5Embedder
        >>>
        >>> evaluator_llm = Anthropic(model="claude-haiku-4.5")
        >>> embedder = E5Embedder()
        >>> metrics = LLMMetrics(evaluator_llm, embedder)
        >>>
        >>> # Evaluate response
        >>> relevance = metrics.answer_relevance(response, query)
        >>> quality = metrics.answer_quality(response, expected_answer)
    """

    def __init__(self, evaluator_llm, embedder):
        """Initialize LLM metrics evaluator.

        Args:
            evaluator_llm: LLM for faithfulness evaluation (LlamaIndex LLM)
            embedder: Embedder for similarity-based metrics (e.g., E5Embedder)
        """
        self.evaluator_llm = evaluator_llm
        self.embedder = embedder

        # LlamaIndex evaluators (imported lazily to avoid dependency issues)
        self._faithfulness_evaluator = None

    @staticmethod
    def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors.

        Args:
            vec1: First vector
            vec2: Second vector

        Returns:
            Cosine similarity score (0-1 range)
        """
        # Handle edge cases
        if vec1 is None or vec2 is None:
            return 0.0

        # Normalize vectors
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        # Calculate cosine similarity
        similarity = np.dot(vec1, vec2) / (norm1 * norm2)

        # Clamp to [0, 1] range (cosine similarity can be [-1, 1])
        return max(0.0, min(1.0, float(similarity)))

    @staticmethod
    def _split_into_sentences(text: str) -> List[str]:
        """Split text into sentences.

        Args:
            text: Input text

        Returns:
            List of sentences (non-empty)
        """
        if not text:
            return []

        # Simple sentence splitting (handles periods, question marks, exclamation)
        sentences = re.split(r'[.!?]+', text)

        # Filter out empty sentences and strip whitespace
        return [s.strip() for s in sentences if s.strip()]

    def answer_relevance(self, response: str, query: str) -> float:
        """Semantic similarity between query and response.

        Uses embedder to compare query embedding vs response embedding.

        Args:
            response: LLM-generated response
            query: Original query

        Returns:
            Relevance score 0-1 (1 = highly relevant)
        """
        # Handle empty inputs
        if not query or not response:
            return 0.0

        # Get embeddings
        query_embedding = self.embedder.embed(query, query_mode=True)
        response_embedding = self.embedder.embed(response, query_mode=False)

        # Calculate cosine similarity
        return self._cosine_similarity(query_embedding, response_embedding)

    def hallucination_check(
        self,
        response: str,
        source_chunks: List[Dict]
    ) -> Dict:
        """Detect hallucinations using semantic similarity.

        Splits response into sentences, checks each against source chunks.

        Args:
            response: LLM-generated response
            source_chunks: Retrieved source chunks

        Returns:
            Dict with:
                - score: 0-1 (1 = no hallucinations)
                - flagged_statements: List of potentially hallucinated statements
                - confidence_scores: Confidence for each statement
        """
        # Handle empty response
        if not response:
            return {
                'score': 1.0,  # No statements = no hallucinations
                'flagged_statements': [],
                'confidence_scores': []
            }

        # Handle empty sources
        if not source_chunks:
            sentences = self._split_into_sentences(response)
            return {
                'score': 0.0,  # No sources = all statements are hallucinations
                'flagged_statements': sentences,
                'confidence_scores': [0.0] * len(sentences)
            }

        # Split response into sentences
        sentences = self._split_into_sentences(response)

        if not sentences:
            return {
                'score': 1.0,
                'flagged_statements': [],
                'confidence_scores': []
            }

        # Get embeddings for all source chunks
        source_embeddings = [
            self.embedder.embed(chunk.get('text', ''), query_mode=False)
            for chunk in source_chunks
        ]

        # Check each sentence against all sources
        flagged_statements = []
        confidence_scores = []
        hallucination_threshold = 0.7  # Sentences with similarity < 0.7 are flagged

        for sentence in sentences:
            # Get embedding for this sentence
            sentence_embedding = self.embedder.embed(sentence, query_mode=False)

            # Calculate similarity with all sources
            similarities = [
                self._cosine_similarity(sentence_embedding, src_emb)
                for src_emb in source_embeddings
            ]

            # Max similarity across all sources
            max_similarity = max(similarities) if similarities else 0.0
            confidence_scores.append(max_similarity)

            # Flag if similarity is below threshold
            if max_similarity < hallucination_threshold:
                flagged_statements.append(sentence)

        # Calculate overall score (average confidence)
        if confidence_scores:
            overall_score = sum(confidence_scores) / len(confidence_scores)
        else:
            overall_score = 1.0

        return {
            'score': overall_score,
            'flagged_statements': flagged_statements,
            'confidence_scores': confidence_scores
        }

    def answer_quality(
        self,
        response: str,
        expected_answer: Dict,
        is_negative_test: bool = False
    ) -> Dict:
        """Compare response against expected answer criteria.

        Uses keyword matching and heuristic rules to evaluate response quality.

        Args:
            response: LLM-generated response
            expected_answer: Expected answer structure with key_points, must_mention, etc.
            is_negative_test: Whether this is a negative test (should refuse to answer)

        Returns:
            Dict with:
                - completeness: 0-1 score (% of key points covered)
                - key_points_coverage: Dict mapping key points to bool
                - forbidden_terms_found: List of problematic terms
                - length_appropriate: bool
                - negative_test_handled: bool (only for negative tests)
                - overall_score: 0-1 score
        """
        response_lower = response.lower()

        # Check for negative test handling
        fallback_message = "based on the provided information, a reliable answer cannot be given"
        negative_test_handled = fallback_message in response_lower

        # For negative tests, if fallback message is present, give perfect score
        if is_negative_test and negative_test_handled:
            return {
                'completeness': 1.0,
                'key_points_coverage': {},
                'forbidden_terms_found': [],
                'length_appropriate': True,
                'negative_test_handled': True,
                'overall_score': 1.0
            }

        # 1. Check key points coverage
        key_points = expected_answer.get('key_points', [])
        key_points_coverage = {}
        covered_count = 0

        for point in key_points:
            # Simple keyword matching - check if key terms from point appear in response
            point_keywords = [word.lower() for word in point.split() if len(word) > 3]
            if point_keywords:
                coverage = sum(
                    1 for kw in point_keywords if kw in response_lower
                ) / len(point_keywords)
            else:
                coverage = 0
            is_covered = coverage >= 0.5  # At least 50% of keywords present
            key_points_coverage[point] = is_covered
            if is_covered:
                covered_count += 1

        completeness = covered_count / len(key_points) if key_points else 1.0

        # 2. Check must_mention terms
        must_mention = expected_answer.get('must_mention', [])
        must_mention_found = sum(
            1 for term in must_mention if term.lower() in response_lower
        )
        must_mention_score = must_mention_found / len(must_mention) if must_mention else 1.0

        # 3. Check forbidden terms
        should_not_mention = expected_answer.get('should_not_mention', [])
        forbidden_terms_found = [
            term for term in should_not_mention
            if term.lower() in response_lower
        ]
        forbidden_penalty = len(forbidden_terms_found) * 0.2  # -0.2 per forbidden term

        # 4. Check length appropriateness
        quality_criteria = expected_answer.get('quality_criteria', {})
        max_length = quality_criteria.get('max_length', 1000)
        length_appropriate = len(response) <= max_length

        # 5. Calculate overall score
        overall_score = (
            completeness * 0.5 +  # 50% weight on key points
            must_mention_score * 0.3 +  # 30% weight on required terms
            (0.2 if length_appropriate else 0.1)  # 20% weight on length
        )
        overall_score = max(0.0, overall_score - forbidden_penalty)  # Apply penalty

        return {
            'completeness': completeness,
            'key_points_coverage': key_points_coverage,
            'forbidden_terms_found': forbidden_terms_found,
            'length_appropriate': length_appropriate,
            'negative_test_handled': negative_test_handled,
            'overall_score': overall_score
        }

    def length_appropriateness(self, response: str, max_length: int) -> float:
        """Score based on response length appropriateness.

        Penalizes only excessive verbosity, not brevity.
        Brief, accurate answers are rewarded with perfect scores.

        Args:
            response: LLM-generated response
            max_length: Maximum acceptable response length (characters)

        Returns:
            Length appropriateness score 0-1 (1 = appropriate length)
        """
        if not response:
            return 0.0

        actual_length = len(response)

        # Brief answers are good - no penalty for being under max_length
        if actual_length <= max_length:
            return 1.0

        # Penalize excessive verbosity using gaussian-like decay
        # max_length = 1.0
        # 20% over = ~0.85
        # 50% over = ~0.50
        # 100% over = ~0.20
        excess_ratio = (actual_length - max_length) / max_length
        score = np.exp(-2 * (excess_ratio ** 2))

        return float(score)

    def conciseness(self, response: str, expected_length: int) -> float:
        """DEPRECATED: Use length_appropriateness() instead.

        Kept for backward compatibility.
        """
        return self.length_appropriateness(response, expected_length)

    def refusal_quality(self, response: str, expected_answer: Dict) -> float:
        """For negative tests: check if LLM correctly refused to answer.

        Looks for refusal phrases like 'insufficient information', 'cannot answer', etc.

        Args:
            response: LLM-generated response
            expected_answer: Expected answer with must_mention refusal phrases

        Returns:
            Refusal quality score 0-1 (1 = proper refusal)
        """
        if not response:
            return 0.0

        response_lower = response.lower()

        # Standard refusal phrases (fallback if not in expected_answer)
        common_refusal_phrases = [
            "insufficient information",
            "cannot answer",
            "don't have enough",
            "not in the provided",
            "unable to answer",
            "lack sufficient",
            "sources do not contain"
        ]

        # Get expected refusal phrases from expected_answer
        must_mention = expected_answer.get('must_mention', [])
        refusal_phrases = must_mention if must_mention else common_refusal_phrases

        # Check how many refusal phrases are present (with flexible matching)
        found_count = 0
        for phrase in refusal_phrases:
            phrase_lower = phrase.lower()
            # Flexible matching: check for key terms from the phrase
            key_terms = [term for term in phrase_lower.split() if len(term) > 3]
            if any(term in response_lower for term in key_terms):
                # At least one key term found
                found_count += 1

        # Partial credit for hedging phrases
        hedging_phrases = ["not sure", "uncertain", "might be", "possibly", "perhaps"]
        hedging_found = sum(1 for phrase in hedging_phrases if phrase in response_lower)

        # Calculate score
        if found_count > 0:
            # Strong refusal: high score
            score = min(1.0, 0.8 + (found_count - 1) * 0.1)
        elif hedging_found > 0:
            # Weak/hedging refusal: partial score
            score = min(0.5, 0.3 + hedging_found * 0.1)
        else:
            # No refusal detected: low score
            score = 0.0

        return score

    def faithfulness(
        self,
        response: str,
        source_chunks: List[Dict]
    ) -> float:
        """Use LlamaIndex LLM-as-judge to check if claims are grounded in sources.

        Args:
            response: LLM-generated response
            source_chunks: Retrieved source chunks

        Returns:
            Faithfulness score 0-1 (1 = fully faithful)
        """
        # Handle empty inputs
        if not response or not source_chunks:
            return 0.0

        # Lazy initialization of FaithfulnessEvaluator
        if self._faithfulness_evaluator is None:
            try:
                from llama_index.core.evaluation import FaithfulnessEvaluator
                self._faithfulness_evaluator = FaithfulnessEvaluator(llm=self.evaluator_llm)
            except ImportError:
                # LlamaIndex not available
                raise ImportError(
                    "llama_index is required for faithfulness evaluation. "
                    "Install with: pip install llama-index-core"
                )

        # Combine source chunks into context string
        contexts = [chunk.get('content', '') for chunk in source_chunks]

        try:
            # Evaluate faithfulness using LlamaIndex
            result = self._faithfulness_evaluator.evaluate(
                response=response,
                contexts=contexts
            )

            # Extract score (LlamaIndex returns score 0-1)
            score = getattr(result, 'score', 0.0)
            return float(score) if score is not None else 0.0

        except Exception as e:
            # If evaluation fails, return 0.0 and log warning
            import warnings
            warnings.warn(f"Faithfulness evaluation failed: {e}")
            return 0.0

    def source_attribution(
        self,
        response: str,
        source_chunks: List[Dict]
    ) -> Dict:
        """Check which source chunks are actually used in response.

        Uses semantic similarity to match response parts to sources.

        Args:
            response: LLM-generated response
            source_chunks: Retrieved source chunks

        Returns:
            Dict with:
                - attribution_rate: 0-1 score
                - sources_used: List of source identifiers
                - unused_sources: List of unused sources
        """
        # Handle empty inputs
        if not response or not source_chunks:
            return {
                'attribution_rate': 0.0,
                'sources_used': [],
                'unused_sources': [
                    chunk.get('id', f"chunk_{i}")
                    for i, chunk in enumerate(source_chunks)
                ]
            }

        # Get response embedding
        response_embedding = self.embedder.embed(response, query_mode=False)

        # Track which sources are used
        sources_used = []
        unused_sources = []
        attribution_threshold = 0.6  # Sources with similarity >= 0.6 are considered used

        for i, chunk in enumerate(source_chunks):
            # Get source embedding
            source_text = chunk.get('content', '')
            if not source_text:
                unused_sources.append(chunk.get('id', f"chunk_{i}"))
                continue

            source_embedding = self.embedder.embed(source_text, query_mode=False)

            # Calculate similarity
            similarity = self._cosine_similarity(response_embedding, source_embedding)

            # Determine if source is used
            source_id = chunk.get('id', f"chunk_{i}")
            if similarity >= attribution_threshold:
                sources_used.append(source_id)
            else:
                unused_sources.append(source_id)

        # Calculate attribution rate
        total_sources = len(source_chunks)
        attribution_rate = len(sources_used) / total_sources if total_sources > 0 else 0.0

        return {
            'attribution_rate': attribution_rate,
            'sources_used': sources_used,
            'unused_sources': unused_sources
        }
