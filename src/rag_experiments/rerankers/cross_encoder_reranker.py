"""Direct cross-encoder reranker using sentence-transformers (no LlamaIndex wrapper).

For standard sequence-classification models that work with sentence_transformers.CrossEncoder:
- BAAI/bge-reranker-v2-m3 (568M, XLMRoberta)
- cross-encoder/ms-marco-MiniLM-L-6-v2 (22M, legacy)

NOT for mxbai-rerank-v2 models (use MxbaiReranker) or Qwen3-Reranker (use QwenReranker).
"""

import logging
from typing import List, Dict, Any, Optional

from sentence_transformers import CrossEncoder

from ..base import Reranker

logger = logging.getLogger(__name__)


class CrossEncoderReranker(Reranker):
    """Reranker using sentence-transformers CrossEncoder directly.

    Scores each (query, document) pair via a cross-encoder forward pass.
    More control and less overhead than the LlamaIndex-wrapped SentenceTransformerReranker.

    Example:
        >>> reranker = CrossEncoderReranker(model="BAAI/bge-reranker-v2-m3")
        >>> chunks = store.query(embedding, k=100)
        >>> reranked = reranker.rerank(chunks, "What is SageMaker?")[:5]
    """

    def __init__(
        self,
        model: str,
        top_n: Optional[int] = None,
        batch_size: int = 64,
    ):
        """Initialize cross-encoder reranker.

        Args:
            model: HuggingFace model ID (e.g. "BAAI/bge-reranker-v2-m3")
            top_n: Max chunks to return (None = return all, reranked)
            batch_size: Batch size for cross-encoder inference
        """
        self.model_name = model
        self.top_n = top_n
        self.batch_size = batch_size
        self.cross_encoder = CrossEncoder(model, trust_remote_code=True)

        logger.info(
            f"CrossEncoderReranker initialized "
            f"(model: {model}, top_n: {top_n}, batch_size: {batch_size})"
        )

    def rerank(
        self,
        chunks: List[Dict[str, Any]],
        query: str,
    ) -> List[Dict[str, Any]]:
        """Rerank chunks by cross-encoder relevance score.

        Args:
            chunks: Retrieved chunks (content, metadata, distance, id)
            query: Original query string

        Returns:
            Chunks sorted by rerank_score descending, limited to top_n if set.
            Each chunk gets a 'rerank_score' field added.
        """
        if not chunks:
            return []

        # Build (query, document) pairs for the cross-encoder
        pairs = [(query, c['content']) for c in chunks]
        scores = self.cross_encoder.predict(pairs, batch_size=self.batch_size)

        # Sort by score descending (higher = more relevant)
        ranked = sorted(
            zip(chunks, scores), key=lambda x: x[1], reverse=True
        )

        limit = self.top_n or len(ranked)
        result = []
        for chunk, score in ranked[:limit]:
            result.append({**chunk, 'rerank_score': float(score)})

        logger.debug(
            f"Reranked {len(chunks)} chunks to {len(result)} "
            f"using {self.model_name}"
        )

        return result
