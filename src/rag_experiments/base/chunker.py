"""Abstract base class for text chunking strategies.

This module defines the interface that all chunking implementations must follow.
Enables Strategy pattern for different chunking approaches (fixed-size, recursive, semantic, etc.).
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional


class Chunker(ABC):
    """Abstract base class for text chunking strategies.

    All chunker implementations must inherit from this class and implement the chunk() method.
    This ensures a consistent interface across different chunking strategies.

    Example:
        >>> class FixedChunker(Chunker):
        ...     def chunk(self, text, metadata=None):
        ...         # Implementation here
        ...         return chunks
        >>>
        >>> chunker = FixedChunker()
        >>> chunks = chunker.chunk("Long text...", metadata={'source': 'doc.pdf'})
    """

    @abstractmethod
    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Split text into chunks.

        Args:
            text: Text to chunk into smaller pieces
            metadata: Optional metadata to attach to each chunk (e.g., source, page_number)

        Returns:
            List of chunk dictionaries, each containing:
                - content: The chunked text
                - metadata: Combined source metadata + chunk-specific metadata
                  (e.g., chunk_id, chunk_start, chunk_end)
        """
        pass
