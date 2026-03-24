"""Simple similarity-based filtering re-ranker."""

from typing import List, Dict, Any, Optional
import logging
from llama_index.core.postprocessor import SimilarityPostprocessor

from ..base import Reranker
from .utils import chunks_to_nodes, nodes_to_chunks
from ..defaults import DEFAULT_SIMILARITY_CUTOFF

logger = logging.getLogger(__name__)


class SimilarityReranker(Reranker):
    """Filter by similarity cutoff (fast, no API calls, no model).

    Simple filtering based on existing similarity scores.
    Not true re-ranking, but very fast. Good for development/baseline.

    Example:
        >>> from rag_experiments.rerankers import SimilarityReranker
        >>>
        >>> reranker = SimilarityReranker(similarity_cutoff=0.7, top_n=5)
        >>> chunks = rag.retrieve("What is SageMaker?", k=10)
        >>> filtered = reranker.rerank(chunks, "What is SageMaker?")
        >>> # Returns chunks with similarity > 0.7, up to 5 chunks
    """

    def __init__(
        self,
        similarity_cutoff: float = DEFAULT_SIMILARITY_CUTOFF,
        top_n: Optional[int] = None
    ):
        """Initialize similarity reranker.

        Args:
            similarity_cutoff: Minimum similarity score (0-1)
                (default from defaults.DEFAULT_SIMILARITY_CUTOFF)
            top_n: Return top N after filtering (None = all above cutoff)

        Note:
            Default values imported from defaults.py (single source of truth).
        """
        self.similarity_cutoff = similarity_cutoff
        self.top_n = top_n

        self.postprocessor = SimilarityPostprocessor(
            similarity_cutoff=similarity_cutoff
        )

        logger.info(
            f"SimilarityReranker initialized "
            f"(cutoff: {similarity_cutoff}, top_n: {top_n})"
        )

    def rerank(
        self,
        chunks: List[Dict[str, Any]],
        query: str
    ) -> List[Dict[str, Any]]:
        """Filter chunks by similarity cutoff.

        Args:
            chunks: Retrieved chunks from RAGEngine
            query: Original query string (not used, kept for interface consistency)

        Returns:
            Filtered chunks above similarity cutoff, limited to top_n if specified
        """
        if not chunks:
            return []

        # Convert to LlamaIndex nodes
        nodes = chunks_to_nodes(chunks)

        # Filter by similarity
        filtered_nodes = self.postprocessor.postprocess_nodes(
            nodes,
            query_str=query
        )

        # Apply top_n limit if specified
        if self.top_n:
            filtered_nodes = filtered_nodes[:self.top_n]

        # Convert back to chunks
        filtered_chunks = nodes_to_chunks(filtered_nodes)

        logger.debug(
            f"Filtered {len(chunks)} chunks to {len(filtered_chunks)} "
            f"(cutoff: {self.similarity_cutoff})"
        )

        return filtered_chunks
