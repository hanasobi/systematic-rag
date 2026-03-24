"""Abstract base class for chunk re-ranking strategies."""

from abc import ABC, abstractmethod
from typing import List, Dict, Any


class Reranker(ABC):
    """Abstract base class for chunk re-ranking.

    Enables Strategy pattern for swappable re-ranking algorithms.
    Follows same pattern as Embedder, Chunker, VectorStore.

    Example:
        >>> from rag_experiments.base import Reranker
        >>> from rag_experiments.rerankers import SentenceTransformerReranker
        >>>
        >>> reranker = SentenceTransformerReranker(top_n=5)
        >>> chunks = rag.retrieve("What is SageMaker?", k=10)
        >>> reranked = reranker.rerank(chunks, "What is SageMaker?")
    """

    @abstractmethod
    def rerank(
        self,
        chunks: List[Dict[str, Any]],
        query: str
    ) -> List[Dict[str, Any]]:
        """Re-rank chunks by relevance to query.

        Args:
            chunks: Retrieved chunks from RAGEngine.retrieve()
                   Each chunk: {'content': str, 'metadata': dict, 'distance': float, 'id': str}
            query: Original query string

        Returns:
            Re-ranked chunks (sorted by relevance, best first)
        """
        pass
