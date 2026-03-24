"""Reranker for Mixedbread mxbai-rerank-v2 models (sequence-classification variant).

Uses AutoModelForSequenceClassification from transformers directly, with the
seq-cls converted models from michaelfeil. No mxbai-rerank library needed.

Supported models:
- michaelfeil/mxbai-rerank-base-v2-seq (0.5B, Apache 2.0)
- michaelfeil/mxbai-rerank-large-v2-seq (1.5B, Apache 2.0)
"""

import logging
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from ..base import Reranker

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

_TASK_PROMPT = (
    "You are a search relevance expert who evaluates how well documents "
    "match search queries. For each query-document pair, carefully analyze "
    "the semantic relationship between them, then provide your binary "
    "relevance judgment (0 for not relevant, 1 for relevant)."
)


def _format_prompt(query: str, document: str, instruction: str = "") -> str:
    """Build the chat-template prompt expected by mxbai-rerank-v2 seq-cls models."""
    instruction_str = f"instruction: {instruction}\n" if instruction else ""
    return (
        f"<|endoftext|><|im_start|>system\n{_SYSTEM_PROMPT}\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{instruction_str}"
        f"query: {query} \n"
        f"document: {document} \n"
        f"{_TASK_PROMPT}\n"
        "Relevance:<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


class MxbaiReranker(Reranker):
    """Reranker using Mixedbread mxbai-rerank-v2 seq-cls models.

    Uses the sequence-classification converted models that work with
    AutoModelForSequenceClassification (no mxbai-rerank library needed).

    Example:
        >>> reranker = MxbaiReranker(model="michaelfeil/mxbai-rerank-base-v2-seq")
        >>> chunks = store.query(embedding, k=100)
        >>> reranked = reranker.rerank(chunks, "What is SageMaker?")[:5]
    """

    def __init__(
        self,
        model: str,
        top_n: Optional[int] = None,
        batch_size: int = 16,
    ):
        """Initialize mxbai reranker.

        Args:
            model: HuggingFace model ID (e.g. "michaelfeil/mxbai-rerank-base-v2-seq")
            top_n: Max chunks to return (None = return all, reranked)
            batch_size: Batch size for inference
        """
        self.model_name = model
        self.top_n = top_n
        self.batch_size = batch_size
        self._tokenizer = AutoTokenizer.from_pretrained(
            model, trust_remote_code=True
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model, trust_remote_code=True
        ).eval().to(device)

        logger.info(
            f"MxbaiReranker initialized "
            f"(model: {model}, top_n: {top_n}, batch_size: {batch_size})"
        )

    def rerank(
        self,
        chunks: List[Dict[str, Any]],
        query: str,
    ) -> List[Dict[str, Any]]:
        """Rerank chunks using mxbai seq-cls model.

        Args:
            chunks: Retrieved chunks (content, metadata, distance, id)
            query: Original query string

        Returns:
            Chunks sorted by rerank_score descending, limited to top_n if set.
            Each chunk gets a 'rerank_score' field added.
        """
        if not chunks:
            return []

        # Score all chunks in batches
        all_scores: List[float] = []
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i:i + self.batch_size]
            prompts = [_format_prompt(query, c['content']) for c in batch]
            inputs = self._tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=8192,
            )
            # Move to model device
            device = next(self._model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._model(**inputs)
            # logits shape: (batch, 2) — class 1 = relevant
            batch_scores = outputs.logits[:, 1].tolist()
            all_scores.extend(batch_scores)

        # Sort by score descending
        ranked = sorted(
            zip(chunks, all_scores), key=lambda x: x[1], reverse=True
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
