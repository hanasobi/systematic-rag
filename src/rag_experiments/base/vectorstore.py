"""Abstract base class for vector storage backends.

This module defines the interface that all vector store implementations must follow.
Enables Strategy pattern for different vector databases (ChromaDB, Qdrant, Pinecone, etc.).
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import numpy as np


class VectorStore(ABC):
    """Abstract base class for vector storage backends.

    All vector store implementations must inherit from this class and implement
    all abstract methods. This ensures a consistent interface across different
    vector database backends.

    Example:
        >>> class ChromaVectorStore(VectorStore):
        ...     def add(self, chunks, embeddings):
        ...         # ChromaDB-specific implementation
        ...         pass
        >>>
        >>> store = ChromaVectorStore()
        >>> store.add(chunks, embeddings)
        >>> results = store.query(query_embedding, k=5)
    """

    @abstractmethod
    def add(self, chunks: List[Dict[str, Any]], embeddings: np.ndarray) -> None:
        """Add chunks with their embeddings to the vector store.

        Args:
            chunks: List of chunk dictionaries, each containing:
                   - content: The text content
                   - metadata: Dictionary with source, chunk_id, etc.
            embeddings: Numpy array of shape (len(chunks), embedding_dim)
                       Each row is the embedding for the corresponding chunk
        """
        pass

    @abstractmethod
    def query(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve the k most similar chunks to the query embedding.

        Args:
            query_embedding: Query vector of shape (embedding_dim,)
            k: Number of results to return (default: 5)
            filters: Optional metadata filters

        Returns:
            List of dictionaries, each containing:
                - content: The chunk text
                - metadata: The chunk metadata
                - distance: Similarity score
        """
        pass

    @abstractmethod
    def delete_by_source(self, source_path: str) -> int:
        """Delete all chunks from a specific source document.

        Args:
            source_path: Path to source document (matches metadata['source'])

        Returns:
            Number of chunks deleted
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Clear all data from the vector store.

        WARNING: This operation cannot be undone.
        """
        pass

    @abstractmethod
    def count(self) -> int:
        """Get the total number of chunks in the vector store.

        Returns:
            Total count of stored chunks
        """
        pass

    @abstractmethod
    def get_all_metadata(self) -> List[Dict[str, Any]]:
        """Get metadata for all chunks in the vector store.

        This is used for change detection and building an in-memory index
        of what's currently in the vectorDB.

        Returns:
            List of metadata dictionaries, one per chunk.
        """
        pass
