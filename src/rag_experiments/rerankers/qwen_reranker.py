"""LLM-based reranker using Qwen3-Reranker models.

Scores relevance via yes/no token probability from a causal language model.
Uses the Qwen3 prompt format with <Instruct>, <Query>, <Document> tags.

Supported models:
- Qwen/Qwen3-Reranker-0.6B (0.6B params, Apache 2.0)

NOT for standard cross-encoder models (use CrossEncoderReranker) or
mxbai-rerank-v2 models (use MxbaiReranker).
"""

import logging
from typing import List, Dict, Any, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from ..base import Reranker

logger = logging.getLogger(__name__)

_DEFAULT_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)


class QwenReranker(Reranker):
    """LLM-based reranker using Qwen3-Reranker.

    Scores each (query, document) pair by computing P(yes) from the model's
    yes/no token logits at the last position. Higher P(yes) = more relevant.

    Example:
        >>> reranker = QwenReranker(model="Qwen/Qwen3-Reranker-0.6B")
        >>> chunks = store.query(embedding, k=100)
        >>> reranked = reranker.rerank(chunks, "What is SageMaker?")[:5]
    """

    def __init__(
        self,
        model: str = "Qwen/Qwen3-Reranker-0.6B",
        top_n: Optional[int] = None,
        batch_size: int = 8,
        instruction: str = _DEFAULT_INSTRUCTION,
    ):
        self.model_name = model
        self.top_n = top_n
        self.batch_size = batch_size
        self.instruction = instruction

        self.tokenizer = AutoTokenizer.from_pretrained(model, padding_side='left')
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModelForCausalLM.from_pretrained(model).eval().to(device)

        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")

        logger.info(
            f"QwenReranker initialized "
            f"(model: {model}, top_n: {top_n}, batch_size: {batch_size})"
        )

    def _format_prompt(self, query: str, document: str) -> str:
        """Format a single query-document pair as a Qwen3 reranker prompt."""
        return (
            f"<Instruct>{self.instruction}</Instruct>\n"
            f"<Query>{query}</Query>\n"
            f"<Document>{document}</Document>"
        )

    def rerank(
        self,
        chunks: List[Dict[str, Any]],
        query: str,
    ) -> List[Dict[str, Any]]:
        """Rerank chunks by LLM yes/no relevance probability.

        Args:
            chunks: Retrieved chunks (content, metadata, distance, id)
            query: Original query string

        Returns:
            Chunks sorted by P(yes) descending, limited to top_n if set.
            Each chunk gets a 'rerank_score' field (probability 0-1).
        """
        if not chunks:
            return []

        prompts = [
            self._format_prompt(query, c['content']) for c in chunks
        ]

        all_scores = []
        for i in range(0, len(prompts), self.batch_size):
            batch_prompts = prompts[i:i + self.batch_size]
            inputs = self.tokenizer(
                batch_prompts,
                padding=True,
                truncation=True,
                return_tensors='pt',
            )
            device = next(self.model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)

            logits = outputs.logits[:, -1, :]
            yes_no_logits = logits[:, [self.token_true_id, self.token_false_id]]
            probs = torch.softmax(yes_no_logits, dim=-1)
            yes_probs = probs[:, 0]

            all_scores.extend(yes_probs.tolist())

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
