"""Abstract base class for RAG evaluation strategies."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any


class Evaluator(ABC):
    """Abstract base class for RAG evaluation.

    Enables Strategy pattern for swappable evaluation frameworks.
    Follows same pattern as Embedder, Chunker, VectorStore, Reranker.

    Example:
        >>> from rag_experiments.base import Evaluator
        >>> from rag_experiments.evaluators import LlamaIndexEvaluator
        >>> from llama_index.llms.openai import OpenAI
        >>>
        >>> eval_llm = OpenAI(model="gpt-4o")
        >>> evaluator = LlamaIndexEvaluator(llm=eval_llm)
        >>>
        >>> result = await evaluator.evaluate(
        ...     query="What is SageMaker?",
        ...     response="Amazon SageMaker is...",
        ...     chunks=[{'content': '...', 'metadata': {}, 'distance': 0.2}]
        ... )
        >>> print(f"Faithfulness: {result['faithfulness']:.2f}")
    """

    @abstractmethod
    async def evaluate(
        self,
        query: str,
        response: str,
        chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Evaluate RAG quality for a single query.

        Args:
            query: Original user query
            response: Synthesized response
            chunks: Retrieved chunks from RAGEngine.retrieve()
                   Each chunk: {'content': str, 'metadata': dict, 'distance': float, 'id': str}

        Returns:
            {
                'faithfulness': float,  # 0-1 score - is response grounded in chunks?
                'relevancy': float,  # 0-1 score - are chunks relevant to query?
                'passing': bool,  # Quality threshold met
                'feedback': dict  # Detailed feedback per metric
            }
        """
        pass

    @abstractmethod
    async def evaluate_batch(
        self,
        queries: List[str],
        responses: List[str],
        chunks_list: List[List[Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        """Evaluate multiple RAG responses efficiently.

        Args:
            queries: List of queries
            responses: List of responses (same order as queries)
            chunks_list: List of chunk lists (same order as queries)

        Returns:
            List of evaluation results (same format as evaluate()) plus summary:
            [
                {'query': str, 'faithfulness': float, 'relevancy': float, ...},
                ...
                {'summary': True, 'avg_faithfulness': float, 'passing_rate': float}
            ]
        """
        pass
