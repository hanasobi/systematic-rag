"""Hybrid RAG Engine with LlamaIndex synthesis and re-ranking."""

from typing import Dict, Any, Optional
import logging

from .rag_engine import RAGEngine
from .base import Embedder, Chunker, VectorStore, Reranker
from .synthesis import ResponseSynthesizer
from .rerankers import SentenceTransformerReranker
from .defaults import DEFAULT_LLM_PROVIDER, DEFAULT_LLM_MODEL, DEFAULT_RESPONSE_MODE

logger = logging.getLogger(__name__)


class HybridRAGEngine(RAGEngine):
    """RAG Engine with LlamaIndex response synthesis and re-ranking.

    Extends RAGEngine with advanced capabilities:
    - Chunk re-ranking for improved relevance (Strategy pattern)
    - Multi-chunk response generation
    - Source attribution
    - Multiple synthesis modes (tree_summarize, refine, compact, simple)

    Example:
        >>> from rag_experiments import HybridRAGEngine
        >>> from rag_experiments.embedders import BGEEmbedder
        >>> from rag_experiments.chunkers import RecursiveChunker
        >>> from rag_experiments.vectorstores import ChromaVectorStore
        >>> from rag_experiments.rerankers import SentenceTransformerReranker
        >>>
        >>> # Default reranker (SentenceTransformer cross-encoder)
        >>> hybrid_rag = HybridRAGEngine(
        ...     embedder=BGEEmbedder(),
        ...     chunker=RecursiveChunker(),
        ...     vectorstore=ChromaVectorStore(),
        ...     llm_provider="openai",
        ...     model_name="gpt-4o-mini"
        ... )
        >>>
        >>> # Custom reranker (dependency injection)
        >>> custom_reranker = SentenceTransformerReranker(top_n=3)
        >>> hybrid_rag = HybridRAGEngine(..., reranker=custom_reranker)
        >>>
        >>> # Index documents (same as RAGEngine)
        >>> hybrid_rag.index_document('data/raw/exam-guide.pdf')
        >>>
        >>> # Retrieve + re-rank + synthesize response
        >>> result = hybrid_rag.synthesize("What is SageMaker?", k=10)
        >>> print(result['response'])
        "Amazon SageMaker is a fully managed machine learning service..."
        >>> print(f"Used {len(result['source_nodes'])} sources")
    """

    def __init__(
        self,
        embedder: Embedder,
        chunker: Chunker,
        vectorstore: VectorStore,
        llm_provider: str = DEFAULT_LLM_PROVIDER,
        model_name: str = DEFAULT_LLM_MODEL,
        response_mode: str = DEFAULT_RESPONSE_MODE,
        api_key: Optional[str] = None,
        reranker: Optional[Reranker] = None
    ):
        """Initialize hybrid RAG engine with dependency injection.

        Args:
            embedder: Embedder implementation
            chunker: Chunker implementation
            vectorstore: VectorStore implementation
            llm_provider: LLM provider for synthesis ('openai' or 'anthropic')
                (default from defaults.DEFAULT_LLM_PROVIDER)
            model_name: Model name (e.g., 'gpt-4o-mini', 'claude-3-haiku-20240307')
                (default from defaults.DEFAULT_LLM_MODEL)
            response_mode: Synthesis mode (tree_summarize, refine, compact, simple_summarize)
                (default from defaults.DEFAULT_RESPONSE_MODE)
            api_key: Optional API key (if not set in environment)
            reranker: Optional Reranker implementation
                (default: SentenceTransformerReranker with top_n=5)

        Note:
            Default values imported from defaults.py (single source of truth).
        """
        # Initialize base RAGEngine
        super().__init__(embedder, chunker, vectorstore)

        # Initialize response synthesizer
        self.synthesizer = ResponseSynthesizer(
            llm_provider=llm_provider,
            model_name=model_name,
            response_mode=response_mode,
            api_key=api_key
        )

        # Initialize reranker with Strategy pattern (dependency injection)
        self.reranker = reranker or SentenceTransformerReranker(top_n=5)

        logger.info(
            f"HybridRAGEngine initialized "
            f"(synthesis: {llm_provider}/{model_name}, "
            f"reranker: {self.reranker.__class__.__name__})"
        )

    def synthesize(
        self,
        query: str,
        k: int = 10,
        filter_metadata: Optional[Dict[str, Any]] = None,
        similarity_threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """Retrieve chunks, re-rank, optionally filter by similarity, and synthesize response.

        Combines retrieval (from base RAGEngine), re-ranking, optional filtering,
        and response synthesis.

        Args:
            query: User query
            k: Number of chunks to retrieve (default: 10). Should be larger than
               reranker.top_n to give reranker more candidates.
            filter_metadata: Optional metadata filters (e.g., {'certifications': 'MLA-C01'})
            similarity_threshold: Optional minimum similarity score (0-1).
                If set, only chunks with similarity >= threshold are used for synthesis.
                Similarity = 1 - (distance / 2), where distance is cosine distance.
                Default: None (no filtering, use all re-ranked chunks)
                Recommended values:
                  - 0.3: Filter out clear noise while preserving context
                  - 0.5: Aggressive filtering, may remove marginal matches

        Returns:
            {
                'response': str,  # Synthesized response
                'source_nodes': List[dict],  # Source chunks with scores
                'metadata': dict,  # Synthesis metadata
                'query': str  # Original query
            }

        Example:
            >>> # Retrieve 10, re-rank to top 5, synthesize (no filtering)
            >>> result = hybrid_rag.synthesize("What is SageMaker?", k=10)
            >>> print(result['response'])
            "Amazon SageMaker is a fully managed machine learning service..."

            >>> # With similarity threshold (filter out low-relevance chunks)
            >>> result = hybrid_rag.synthesize(
            ...     "What is SageMaker?",
            ...     k=10,
            ...     similarity_threshold=0.3
            ... )
            >>> # Only chunks with similarity >= 0.3 used for synthesis
        """
        # 1. Retrieve relevant chunks using base RAGEngine
        chunks = self.retrieve(query, k=k, filter_metadata=filter_metadata)

        logger.info(f"Retrieved {len(chunks)} chunks")

        # 2. Re-rank chunks using injected strategy
        logger.debug(f"Re-ranking with {self.reranker.__class__.__name__}")
        chunks = self.reranker.rerank(chunks, query)
        logger.info(f"After re-ranking: {len(chunks)} chunks")

        # 3. Optional similarity threshold filtering
        if similarity_threshold is not None:
            # Convert distance to similarity score (cosine distance -> similarity)
            # Similarity = 1 - (distance / 2), where distance is typically 0-2
            chunks_before = len(chunks)
            chunks = [
                chunk for chunk in chunks
                if (1.0 - (chunk.get('distance', 1.0) / 2.0)) >= similarity_threshold
            ]
            chunks_after = len(chunks)
            logger.info(
                f"After similarity filtering (>= {similarity_threshold}): "
                f"{chunks_after} chunks (filtered out {chunks_before - chunks_after})"
            )

            if not chunks:
                logger.warning(
                    f"All chunks filtered out by threshold {similarity_threshold}. "
                    "Returning 'no information found' response."
                )

        # 4. Synthesize response from filtered chunks
        synthesis_result = self.synthesizer.synthesize(query, chunks)

        # 5. Return combined result
        return {
            **synthesis_result,
            'query': query
        }
