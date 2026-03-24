"""RAG evaluation using LlamaIndex metrics."""

from typing import List, Dict, Any
import logging
from llama_index.core.evaluation import (
    FaithfulnessEvaluator,
    RelevancyEvaluator,
    BatchEvalRunner
)

from ..base import Evaluator

logger = logging.getLogger(__name__)


class LlamaIndexEvaluator(Evaluator):
    """Evaluate RAG quality using LlamaIndex evaluation framework.

    Implements the Evaluator strategy using LlamaIndex's built-in metrics.
    Uses a separate LLM for evaluation (best practice: stronger than synthesis LLM).

    Provides:
    - Faithfulness: Is response grounded in source chunks?
    - Relevancy: Are chunks relevant to the query?
    - Batch evaluation for multiple queries

    Example:
        >>> from llama_index.llms.openai import OpenAI
        >>> from rag_experiments.evaluators import LlamaIndexEvaluator
        >>>
        >>> # Use stronger model for evaluation (best practice)
        >>> eval_llm = OpenAI(model="gpt-5")  # Separate from synthesis LLM!
        >>> evaluator = LlamaIndexEvaluator(llm=eval_llm)
        >>>
        >>> result = await evaluator.evaluate(
        ...     query="What is SageMaker?",
        ...     response="Amazon SageMaker is...",
        ...     chunks=[{'content': '...', 'metadata': {}, 'distance': 0.2}]
        ... )
        >>> print(f"Faithfulness: {result['faithfulness']:.2f}")
        >>> print(f"Relevancy: {result['relevancy']:.2f}")
    """

    def __init__(self, llm):
        """Initialize LlamaIndex evaluators.

        Args:
            llm: LlamaIndex LLM instance for evaluation
                IMPORTANT: Should be different/stronger than synthesis LLM!
                Recommended: OpenAI(model="gpt-5") - cheaper + better than gpt-4o
        """
        self.llm = llm

        # Create individual evaluators
        self.faithfulness_evaluator = FaithfulnessEvaluator(llm=llm)
        self.relevancy_evaluator = RelevancyEvaluator(llm=llm)

        # Batch runner for efficient evaluation
        self.eval_runner = BatchEvalRunner(
            {
                "faithfulness": self.faithfulness_evaluator,
                "relevancy": self.relevancy_evaluator
            },
            workers=4
        )

        logger.info(f"LlamaIndexEvaluator initialized with {llm.__class__.__name__}")

    async def evaluate(
        self,
        query: str,
        response: str,
        chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Evaluate a single RAG response.

        Args:
            query: Original user query
            response: Synthesized response
            chunks: Retrieved chunks from RAGEngine.retrieve()
                   Each chunk: {'content': str, 'metadata': dict, 'distance': float, 'id': str}

        Returns:
            {
                'faithfulness': float,  # 0-1 score
                'relevancy': float,  # 0-1 score
                'passing': bool,  # Both scores > 0.7
                'feedback': dict  # Detailed feedback
            }

        Example:
            >>> result = await evaluator.evaluate(
            ...     query="What is SageMaker?",
            ...     response="SageMaker is an ML service...",
            ...     chunks=[{'content': 'SageMaker provides...', 'distance': 0.2}]
            ... )
            >>> if result['passing']:
            ...     print("High quality response!")
        """
        # Extract context from chunks
        contexts = [chunk.get('content', '') for chunk in chunks]

        # Run evaluations using aevaluate_response_strs (single response evaluation)
        eval_results = await self.eval_runner.aevaluate_response_strs(
            queries=[query],
            response_strs=[response],
            contexts_list=[contexts]
        )

        # BatchEvalRunner returns dict keyed by metric name:
        # {'faithfulness': [EvalResult], 'relevancy': [EvalResult]}
        # We need to reorganize by query index
        faithfulness_results = eval_results.get('faithfulness', [])
        relevancy_results = eval_results.get('relevancy', [])

        # Extract first result (only one query)
        faithfulness_result = faithfulness_results[0] if faithfulness_results else None
        relevancy_result = relevancy_results[0] if relevancy_results else None

        faithfulness_score = (
            faithfulness_result.score
            if (faithfulness_result and faithfulness_result.score is not None)
            else 0.0
        )
        relevancy_score = (
            relevancy_result.score
            if (relevancy_result and relevancy_result.score is not None)
            else 0.0
        )

        # Get feedback
        faithfulness_feedback = (
            faithfulness_result.feedback
            if (faithfulness_result and faithfulness_result.feedback)
            else ""
        )
        relevancy_feedback = (
            relevancy_result.feedback
            if (relevancy_result and relevancy_result.feedback)
            else ""
        )

        return {
            'faithfulness': faithfulness_score,
            'relevancy': relevancy_score,
            'passing': faithfulness_score > 0.7 and relevancy_score > 0.7,
            'feedback': {
                'faithfulness': faithfulness_feedback,
                'relevancy': relevancy_feedback
            }
        }

    async def evaluate_batch(
        self,
        queries: List[str],
        responses: List[str],
        chunks_list: List[List[Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        """Evaluate multiple RAG responses in batch.

        Args:
            queries: List of queries
            responses: List of responses
            chunks_list: List of chunk lists (same order as queries)

        Returns:
            List of evaluation results, each with additional aggregate stats:
            [
                {
                    'query': str,
                    'faithfulness': float,
                    'relevancy': float,
                    'passing': bool,
                    'feedback': dict
                },
                ...
            ]
            Plus summary stats in last item:
            {
                'summary': True,
                'avg_faithfulness': float,
                'avg_relevancy': float,
                'passing_rate': float
            }
        """
        # Extract contexts from chunks
        contexts_list = [
            [chunk.get('content', '') for chunk in chunks]
            for chunks in chunks_list
        ]

        # Run batch evaluation
        eval_results = await self.eval_runner.aevaluate_response_strs(
            queries=queries,
            response_strs=responses,
            contexts_list=contexts_list
        )

        # BatchEvalRunner returns dict keyed by metric name:
        # {'faithfulness': [EvalResult1, EvalResult2, ...],
        #  'relevancy': [EvalResult1, EvalResult2, ...]}
        faithfulness_results = eval_results.get('faithfulness', [])
        relevancy_results = eval_results.get('relevancy', [])

        results = []
        for i in range(len(queries)):
            faithfulness_result = (
                faithfulness_results[i]
                if i < len(faithfulness_results)
                else None
            )
            relevancy_result = (
                relevancy_results[i]
                if i < len(relevancy_results)
                else None
            )

            faithfulness_score = (
                faithfulness_result.score
                if (faithfulness_result and faithfulness_result.score is not None)
                else 0.0
            )
            relevancy_score = (
                relevancy_result.score
                if (relevancy_result and relevancy_result.score is not None)
                else 0.0
            )

            faithfulness_feedback = (
                faithfulness_result.feedback
                if (faithfulness_result and faithfulness_result.feedback)
                else ""
            )
            relevancy_feedback = (
                relevancy_result.feedback
                if (relevancy_result and relevancy_result.feedback)
                else ""
            )

            results.append({
                'query': queries[i],
                'faithfulness': faithfulness_score,
                'relevancy': relevancy_score,
                'passing': faithfulness_score > 0.7 and relevancy_score > 0.7,
                'feedback': {
                    'faithfulness': faithfulness_feedback,
                    'relevancy': relevancy_feedback
                }
            })

        # Calculate aggregates
        if results:
            # Calculate averages (type: ignore due to mypy dict inference)
            avg_faithfulness: float = (
                sum(r['faithfulness'] for r in results)  # type: ignore
                / len(results)
            )
            avg_relevancy: float = (
                sum(r['relevancy'] for r in results)  # type: ignore
                / len(results)
            )
            passing_rate: float = (
                sum(1 if r['passing'] else 0 for r in results)  # type: ignore
                / len(results)
            )

            # Add summary as last item
            results.append({
                'summary': True,
                'avg_faithfulness': avg_faithfulness,
                'avg_relevancy': avg_relevancy,
                'passing_rate': passing_rate
            })

        return results
