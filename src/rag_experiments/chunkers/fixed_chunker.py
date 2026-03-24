"""Fixed-size chunking implementation.

This module provides basic fixed-size text chunking with overlap.
Simple implementation - improvements (semantic chunking, etc.) come in Task 3.2.
"""

from typing import List, Dict, Any, Optional
import logging

from ..base import Chunker
from ..defaults import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP

logger = logging.getLogger(__name__)


class FixedChunker(Chunker):
    """Fixed-size chunking strategy with overlap.

    Splits text into chunks of a specified size with optional overlap between chunks.
    Simple character-based chunking without semantic awareness.

    Args:
        chunk_size: Size of each chunk in characters
            (default from defaults.DEFAULT_CHUNK_SIZE)
        overlap: Number of characters to overlap between chunks
            (default from defaults.DEFAULT_CHUNK_OVERLAP)

    Note:
        Default values imported from defaults.py (single source of truth).
        Users can override via config/rag_config.yaml or constructor arguments.

    Example:
        >>> chunker = FixedChunker(chunk_size=512, overlap=50)
        >>> chunks = chunker.chunk("Long document text...", metadata={'source': 'doc.pdf'})
        >>> len(chunks)  # Number of chunks created
        >>> chunks[0]['content']  # First chunk text
    """

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP
    ):
        """Initialize with chunk size and overlap settings."""
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Split text into fixed-size chunks with overlap.

        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to each chunk

        Returns:
            List of chunk dictionaries containing:
                - content: The chunk text
                - metadata: Source metadata + chunk position info
                    - chunk_id: Sequential chunk identifier
                    - chunk_start: Start position in original text
                    - chunk_end: End position in original text
                    - chunk_size: Actual size of this chunk

        Example:
            >>> chunker = FixedChunker(chunk_size=100, overlap=10)
            >>> chunks = chunker.chunk("Long text...", metadata={'source': 'file.pdf'})
            >>> chunks[0]
            {
                'content': 'Long text...',
                'metadata': {
                    'source': 'file.pdf',
                    'chunk_id': 0,
                    'chunk_start': 0,
                    'chunk_end': 100,
                    'chunk_size': 100
                }
            }
        """
        if not text:
            logger.warning("Empty text provided for chunking")
            return []

        if metadata is None:
            metadata = {}

        chunks = []
        start = 0
        chunk_id = 0

        while start < len(text):
            # Calculate end position
            end = start + self.chunk_size

            # Extract chunk (don't go past end of text)
            chunk_content = text[start:min(end, len(text))]

            # Create chunk with metadata
            chunk = {
                'content': chunk_content,
                'metadata': {
                    **metadata,  # Include all source metadata
                    'chunk_id': chunk_id,
                    'chunk_start': start,
                    'chunk_end': min(end, len(text)),
                    'chunk_size': len(chunk_content)
                }
            }

            chunks.append(chunk)

            # Move to next chunk with overlap
            start += self.chunk_size - self.overlap
            chunk_id += 1

        logger.info(
            f"Created {len(chunks)} chunks from {len(text)} characters "
            f"(chunk_size={self.chunk_size}, overlap={self.overlap})"
        )

        return chunks
