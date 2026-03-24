"""Concrete re-ranking implementations using Strategy pattern."""

from typing import Dict, Any
from .sentence_transformer_reranker import SentenceTransformerReranker
from .similarity_reranker import SimilarityReranker
from .llm_reranker import LLMReranker
from .cross_encoder_reranker import CrossEncoderReranker
from .mxbai_reranker import MxbaiReranker
from .qwen_reranker import QwenReranker
from ..defaults import DEFAULT_SENTENCE_TRANSFORMER_MODEL

_ALL_STRATEGIES = (
    "'sentence_transformer', 'similarity', 'llm', "
    "'cross_encoder', 'mxbai', 'qwen'"
)


def create_reranker(config: Dict[str, Any]):
    """Factory function to create reranker from config.

    Args:
        config: Reranking configuration dict with:
            - strategy: Reranker type (see below)
            - top_n: Number of results to keep
            - model: HuggingFace model ID (for cross_encoder, mxbai, qwen)
            - sentence_transformer_model: Model name (for sentence_transformer)
            - similarity_cutoff: Min similarity (for similarity)
            - llm: LLM instance (for llm strategy)

    Strategies:
        - sentence_transformer: LlamaIndex-wrapped cross-encoder
        - similarity: Threshold-based filtering
        - llm: LlamaIndex LLM reranker
        - cross_encoder: Direct sentence-transformers CrossEncoder
        - mxbai: Mixedbread mxbai-rerank-v2 models
        - qwen: Qwen3-Reranker LLM-based reranker

    Returns:
        Reranker instance

    Raises:
        ValueError: If strategy is unknown
    """
    strategy = config.get('strategy')
    top_n = config.get('top_n')

    if strategy == 'sentence_transformer':
        model = config.get('sentence_transformer_model', DEFAULT_SENTENCE_TRANSFORMER_MODEL)
        return SentenceTransformerReranker(model=model, top_n=top_n)

    elif strategy == 'similarity':
        cutoff = config.get('similarity_cutoff', 0.5)
        return SimilarityReranker(similarity_cutoff=cutoff, top_n=top_n)

    elif strategy == 'llm':
        llm = config.get('llm')
        if llm is None:
            raise ValueError("LLM reranker requires 'llm' parameter in config")
        return LLMReranker(llm=llm, top_n=top_n)

    elif strategy == 'cross_encoder':
        model = config.get('model')
        if model is None:
            raise ValueError("cross_encoder strategy requires 'model' in config")
        batch_size = config.get('batch_size', 64)
        return CrossEncoderReranker(model=model, top_n=top_n, batch_size=batch_size)

    elif strategy == 'mxbai':
        model = config.get('model')
        if model is None:
            raise ValueError("mxbai strategy requires 'model' in config")
        batch_size = config.get('batch_size', 16)
        return MxbaiReranker(model=model, top_n=top_n, batch_size=batch_size)

    elif strategy == 'qwen':
        model = config.get('model')
        if model is None:
            raise ValueError("qwen strategy requires 'model' in config")
        batch_size = config.get('batch_size', 8)
        instruction = config.get('instruction')
        kwargs = {'model': model, 'top_n': top_n, 'batch_size': batch_size}
        if instruction is not None:
            kwargs['instruction'] = instruction
        return QwenReranker(**kwargs)

    else:
        raise ValueError(
            f"Unknown reranking strategy: '{strategy}'. "
            f"Must be one of: {_ALL_STRATEGIES}"
        )


__all__ = [
    'SentenceTransformerReranker',
    'SimilarityReranker',
    'LLMReranker',
    'CrossEncoderReranker',
    'MxbaiReranker',
    'QwenReranker',
    'create_reranker'
]
