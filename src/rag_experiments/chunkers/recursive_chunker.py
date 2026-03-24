"""Recursive chunking implementation with semantic boundary detection.

This module provides semantic-aware text chunking that respects natural language
boundaries (paragraphs, sentences, words) rather than arbitrary character positions.
"""

from typing import List, Dict, Any, Optional
import logging

from ..base import Chunker
from ..defaults import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_RECURSIVE_SEPARATORS
)

logger = logging.getLogger(__name__)


class RecursiveChunker(Chunker):
    """Semantic-aware chunking using recursive boundary detection.

    Splits text at natural boundaries in order of preference:
    1. Paragraphs (\\n\\n)
    2. Lines (\\n)
    3. Sentences (. ! ?)
    4. Words (spaces)
    5. Characters (fallback)

    This preserves semantic meaning and produces more coherent chunks
    compared to fixed-size chunking. Both main chunking and overlap respect
    semantic boundaries, ensuring professional-quality output throughout.

    Args:
        chunk_size: Target maximum chunk size in characters
            (default from defaults.DEFAULT_CHUNK_SIZE)
        chunk_overlap: Approximate number of characters to overlap between chunks.
            Overlap respects semantic boundaries, so actual overlap may be less
            than requested to avoid mid-word or mid-sentence splits.
            (default from defaults.DEFAULT_CHUNK_OVERLAP)
        separators: List of separators to try in priority order.
            (default from defaults.DEFAULT_RECURSIVE_SEPARATORS)

    Note:
        Default values imported from defaults.py (single source of truth).
        Users can override via config/rag_config.yaml or constructor arguments.

    Example:
        >>> chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)
        >>> text = "Paragraph 1.\\n\\nParagraph 2.\\n\\nParagraph 3."
        >>> chunks = chunker.chunk(text, metadata={'source': 'doc.pdf'})
        >>> # Chunks will split at paragraph boundaries, not mid-paragraph
        >>> # Overlap will also respect boundaries (no broken words)
    """

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        separators: Optional[List[str]] = None
    ):
        """Initialize recursive chunker with size and separator settings."""
        logger.info("=" * 70)
        logger.info("CHUNKER INITIALIZATION (Runtime Verification)")
        logger.info("=" * 70)
        logger.info("Strategy: RecursiveCharacterTextSplitter")
        logger.info(f"Chunk size: {chunk_size}")
        logger.info(f"Chunk overlap: {chunk_overlap}")
        logger.info(f"Separators: {separators or 'default'}")
        logger.info("=" * 70)

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or DEFAULT_RECURSIVE_SEPARATORS

    def chunk(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Split text recursively at semantic boundaries with boundary-aware overlap.

        Args:
            text: Text to chunk
            metadata: Optional metadata to attach to each chunk

        Returns:
            List of chunk dictionaries containing:
                - content: The chunk text (respects semantic boundaries)
                - metadata: Source metadata + chunk position info

        Note:
            Both main chunking and overlap preserve semantic boundaries.
            Overlap size is approximate to maintain boundary integrity.

        Example:
            >>> chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)
            >>> chunks = chunker.chunk("Para 1.\\n\\nPara 2.")
            >>> len(chunks)  # Number of chunks
            >>> chunks[0]['content']  # First chunk text (clean boundaries)
        """
        if not text:
            logger.warning("Empty text provided for chunking")
            return []

        if metadata is None:
            metadata = {}

        # Split text into raw chunks using recursive algorithm
        raw_chunks = self._recursive_split(text, self.separators)

        # Add overlap between chunks (boundary-aware)
        overlapped_chunks = self._add_overlap_semantic(raw_chunks)

        # Create chunk dictionaries with metadata
        result_chunks = []
        position = 0

        for chunk_id, chunk_text in enumerate(overlapped_chunks):
            chunk = {
                'content': chunk_text,
                'metadata': {
                    **metadata,  # Include all source metadata
                    'chunk_id': chunk_id,
                    'chunk_start': position,
                    'chunk_end': position + len(chunk_text),
                    'chunk_size': len(chunk_text),
                }
            }
            result_chunks.append(chunk)

            # Update position (account for overlap in next iteration)
            position += len(chunk_text) - self.chunk_overlap

        logger.info(
            f"Created {len(result_chunks)} chunks from {len(text)} characters "
            f"(chunk_size={self.chunk_size}, overlap={self.chunk_overlap})"
        )

        return result_chunks

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text using separator hierarchy.

        Tries separators in order until finding one that produces chunks
        within size constraints.

        Args:
            text: Text to split
            separators: List of separators to try (in priority order)

        Returns:
            List of text chunks
        """
        # Base case: text fits within chunk_size
        if len(text) <= self.chunk_size:
            return [text] if text else []

        # Try each separator in order
        for separator in separators:
            if separator == '':
                # Last resort: character-based split
                return self._character_split(text)

            if separator in text:
                # Found a separator - try splitting at it
                chunks = self._split_at_separator(text, separator)

                # Check if all chunks are within size limit
                # If not, we'll need to recursively split the large chunks
                final_chunks = []
                for chunk in chunks:
                    if len(chunk) <= self.chunk_size:
                        final_chunks.append(chunk)
                    else:
                        # Chunk still too large - recursively split with next separators
                        # Find index of current separator to use remaining ones
                        current_idx = separators.index(separator)
                        remaining_seps = separators[current_idx + 1:]
                        final_chunks.extend(self._recursive_split(chunk, remaining_seps))

                return final_chunks

        # Shouldn't reach here (empty separator '' should always match)
        return [text]

    def _split_at_separator(self, text: str, separator: str) -> List[str]:
        """Split text at separator, trying to keep chunks near chunk_size.

        Args:
            text: Text to split
            separator: Separator to split at

        Returns:
            List of text chunks
        """
        if separator == '':
            return self._character_split(text)

        # Split text by separator
        splits = text.split(separator)

        # Reconstruct chunks, keeping separator with the text
        chunks = []
        current_chunk = ""

        for i, split in enumerate(splits):
            # Add separator back (except for last split)
            if i < len(splits) - 1:
                split_with_sep = split + separator
            else:
                split_with_sep = split

            # Check if adding this split would exceed chunk_size
            if current_chunk and len(current_chunk + split_with_sep) > self.chunk_size:
                # Current chunk is complete - save it and start new chunk
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = split_with_sep
            else:
                # Add to current chunk
                current_chunk += split_with_sep

        # Add final chunk
        if current_chunk:
            chunks.append(current_chunk)

        return chunks

    def _character_split(self, text: str) -> List[str]:
        """Split text at character boundaries (fallback for very long words).

        Args:
            text: Text to split

        Returns:
            List of chunks split at chunk_size boundaries
        """
        chunks = []
        for i in range(0, len(text), self.chunk_size):
            chunk = text[i:i + self.chunk_size]
            chunks.append(chunk)
        return chunks

    def _add_overlap_semantic(self, chunks: List[str]) -> List[str]:
        """Add overlap between consecutive chunks while preserving semantic boundaries.

        Finds the nearest separator within the overlap region to avoid mid-word or
        mid-sentence splits. Respects the same separator hierarchy used in main chunking
        (paragraphs > sentences > words).

        Trade-off: Overlap size becomes approximate (may be less than chunk_overlap)
        to maintain semantic integrity. This ensures professional-quality chunks for
        better retrieval and user experience.

        Args:
            chunks: List of text chunks without overlap

        Returns:
            List of chunks with boundary-aware overlap added

        Example:
            >>> # Without semantic overlap (character-based):
            >>> # Chunk 1: "...managed service."
            >>> # Chunk 2: "anaged service.Next text..."  # Mid-word split!
            >>>
            >>> # With semantic overlap (boundary-aware):
            >>> # Chunk 1: "...managed service."
            >>> # Chunk 2: "service.Next text..."  # Word boundary preserved!
        """
        if self.chunk_overlap == 0 or len(chunks) <= 1:
            return chunks

        overlapped_chunks = []

        for i, chunk in enumerate(chunks):
            if i == 0:
                # First chunk - no overlap to add
                overlapped_chunks.append(chunk)
            else:
                # Find semantic boundary for overlap
                prev_chunk = chunks[i - 1]
                overlap_start = max(0, len(prev_chunk) - self.chunk_overlap)
                overlap_region = prev_chunk[overlap_start:]

                # Find nearest separator in overlap region (right-to-left search)
                # Uses same separator hierarchy as main chunking
                best_split = len(prev_chunk)  # Fallback: use end of prev chunk

                for separator in self.separators[:-1]:  # Exclude empty string ''
                    if separator in overlap_region:
                        # Find rightmost occurrence of this separator
                        idx = overlap_region.rfind(separator)
                        # Calculate absolute position in prev_chunk
                        best_split = overlap_start + idx + len(separator)
                        break  # Use first matching separator (highest priority)

                # Extract overlap starting at semantic boundary
                overlap_text = prev_chunk[best_split:]

                # Prepend overlap to current chunk
                overlapped_chunk = overlap_text + chunk
                overlapped_chunks.append(overlapped_chunk)

        return overlapped_chunks
