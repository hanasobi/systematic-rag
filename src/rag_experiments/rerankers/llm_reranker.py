"""LLM-based re-ranking (highest quality, requires API calls)."""

from typing import List, Dict, Any
import logging
from llama_index.core.postprocessor import LLMRerank

from ..base import Reranker
from .utils import chunks_to_nodes, nodes_to_chunks
from ..defaults import DEFAULT_RERANK_TOP_N

logger = logging.getLogger(__name__)


class LLMReranker(Reranker):
    """Re-rank using LLM judgment (most accurate, uses API).

    LLM evaluates each chunk's relevance to query.
    Highest quality but requires API calls.

    Example:
        >>> from rag_experiments.rerankers import LLMReranker
        >>> from llama_index.llms.openai import OpenAI
        >>>
        >>> llm = OpenAI(model="gpt-4o-mini")
        >>> reranker = LLMReranker(llm=llm, top_n=5)
        >>> chunks = rag.retrieve("What is SageMaker?", k=10)
        >>> reranked = reranker.rerank(chunks, "What is SageMaker?")
        >>> # Returns top 5 chunks judged most relevant by LLM
    """

    def __init__(self, llm, top_n: int = DEFAULT_RERANK_TOP_N):
        """Initialize LLM reranker.

        Args:
            llm: LlamaIndex LLM instance (OpenAI, Anthropic, etc.)
            top_n: Return top N chunks after re-ranking
                (default from defaults.DEFAULT_RERANK_TOP_N)

        Note:
            Default values imported from defaults.py (single source of truth).
        """
        self.llm = llm
        self.top_n = top_n

        self.postprocessor = LLMRerank(
            llm=llm,
            top_n=top_n
        )

        logger.info(f"LLMReranker initialized (top_n: {top_n})")

    def rerank(
        self,
        chunks: List[Dict[str, Any]],
        query: str
    ) -> List[Dict[str, Any]]:
        """Re-rank chunks using LLM.

        Args:
            chunks: Retrieved chunks from RAGEngine
            query: Original query string

        Returns:
            Top N chunks reranked by LLM relevance judgment
        """
        if not chunks:
            return []

        # Convert to LlamaIndex nodes
        nodes = chunks_to_nodes(chunks)

        # Re-rank using LLM
        reranked_nodes = self.postprocessor.postprocess_nodes(
            nodes,
            query_str=query
        )

        # Convert back to chunks
        reranked_chunks = nodes_to_chunks(reranked_nodes)

        logger.debug(
            f"Reranked {len(chunks)} chunks to {len(reranked_chunks)} "
            f"using LLM"
        )

        return reranked_chunks
