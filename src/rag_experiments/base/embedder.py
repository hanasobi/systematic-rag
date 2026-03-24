"""Abstract base class for embedding generation strategies.

This module defines the interface that all embedding implementations must follow.
Enables Strategy pattern for different embedding approaches (local models, cloud APIs, etc.).
"""

from abc import ABC, abstractmethod
from typing import List
import numpy as np


class Embedder(ABC):
    """Abstract base class for text embedding strategies.

    All embedder implementations must inherit from this class and implement the embed() method.
    This ensures a consistent interface across different embedding strategies.

    Example:
        >>> class BGEEmbedder(Embedder):
        ...     def embed(self, texts):
        ...         # Load model and generate embeddings
        ...         return embeddings
        >>>
        >>> embedder = BGEEmbedder()
        >>> embeddings = embedder.embed(["text1", "text2"])
        >>> embeddings.shape  # (2, 1024) for bge-large
    """

    @abstractmethod
    def embed(self, texts: List[str], query_mode: bool = False) -> np.ndarray:
        """Convert text strings to vector embeddings.

        Args:
            texts: List of text strings to embed
            query_mode: If True, optimize for query embeddings
                       (E5 uses "query:" prefix).
                       If False, optimize for document/passage embeddings
                       (E5 uses "passage:" prefix).
                       BGE ignores this parameter.
                       Default: False (document mode)

        Returns:
            Numpy array of embeddings with shape (len(texts), embedding_dim).
            Each row is the embedding vector for the corresponding input text.

        Notes:
            - Implementations should handle batching internally for efficiency
            - Implementations may cache embeddings to avoid re-computation
            - E5 models: query_mode affects instruction prefix ("query:" vs "passage:")
            - BGE models: query_mode is ignored (no prefixes used)
        """
        pass
