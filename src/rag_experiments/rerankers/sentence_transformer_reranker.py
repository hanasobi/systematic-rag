"""Sentence Transformer cross-encoder re-ranking (RECOMMENDED DEFAULT)."""

from typing import List, Dict, Any
import logging
from llama_index.core.postprocessor import SentenceTransformerRerank

from ..base import Reranker
from .utils import chunks_to_nodes, nodes_to_chunks
from ..defaults import DEFAULT_SENTENCE_TRANSFORMER_MODEL, DEFAULT_RERANK_TOP_N

logger = logging.getLogger(__name__)


class SentenceTransformerReranker(Reranker):
    """Re-rank using cross-encoder model (local, no API calls).

    Uses sentence-transformers cross-encoder to score query-chunk pairs.
    More accurate than cosine similarity alone, no API costs.

    **Recommended as default** - Best balance of quality and cost.

    Example:
        >>> from rag_experiments.rerankers import SentenceTransformerReranker
        >>>
        >>> reranker = SentenceTransformerReranker(
        ...     model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        ...     top_n=5
        ... )
        >>> chunks = rag.retrieve("What is SageMaker?", k=10)
        >>> reranked = reranker.rerank(chunks, "What is SageMaker?")
        >>> # Returns top 5 most relevant chunks
    """

    def __init__(
        self,
        model: str = DEFAULT_SENTENCE_TRANSFORMER_MODEL,
        top_n: int = DEFAULT_RERANK_TOP_N
    ):
        """Initialize cross-encoder reranker.

        Args:
            model: HuggingFace cross-encoder model
                (default from defaults.DEFAULT_SENTENCE_TRANSFORMER_MODEL)
                - ms-marco-MiniLM-L-6-v2: Fast, good quality (default)
                - ms-marco-MiniLM-L-12-v2: Slower, better quality
            top_n: Return top N chunks after re-ranking
                (default from defaults.DEFAULT_RERANK_TOP_N)

        Note:
            Default values imported from defaults.py (single source of truth).
        """
        self.model = model
        self.top_n = top_n

        self.postprocessor = SentenceTransformerRerank(
            model=model,
            top_n=top_n
        )

        logger.info(
            f"SentenceTransformerReranker initialized "
            f"(model: {model}, top_n: {top_n})"
        )

    def rerank(
        self,
        chunks: List[Dict[str, Any]],
        query: str
    ) -> List[Dict[str, Any]]:
        """Re-rank chunks using cross-encoder.

        Args:
            chunks: Retrieved chunks from RAGEngine
            query: Original query string

        Returns:
            Top N chunks reranked by cross-encoder relevance scores
        """
        if not chunks:
            return []

        # Convert to LlamaIndex nodes
        nodes = chunks_to_nodes(chunks)

        # Re-rank using cross-encoder
        reranked_nodes = self.postprocessor.postprocess_nodes(
            nodes,
            query_str=query
        )

        # Convert back to chunks
        reranked_chunks = nodes_to_chunks(reranked_nodes)

        logger.debug(
            f"Reranked {len(chunks)} chunks to {len(reranked_chunks)} "
            f"using {self.model}"
        )

        return reranked_chunks
