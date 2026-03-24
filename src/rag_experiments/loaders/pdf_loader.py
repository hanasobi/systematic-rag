"""PDF document loader implementation.

This module provides PDF text extraction using pypdf.
Simple implementation focusing on getting text out - improvements come in Phase 3.
"""

from pathlib import Path
from typing import Dict, Any
import logging

from ..base import DocumentLoader
from ..metadata import DocumentMetadata

logger = logging.getLogger(__name__)


class PDFLoader(DocumentLoader):
    """PDF document loader using pypdf.

    Extracts text from PDF files for indexing and search.
    Basic implementation - improvements (better table extraction, etc.) in Task 3.3.

    Example:
        >>> loader = PDFLoader()
        >>> doc = loader.load(Path('exam-guide.pdf'))
        >>> doc['content']  # Extracted text
        >>> doc['metadata']['pages']  # Number of pages
    """

    def load(self, file_path: Path) -> Dict[str, Any]:
        """Extract text from PDF file with page-level tracking.

        Note on Tables and Multi-Column Layouts:
            pypdf has limitations with complex layouts:
            - Tables: Structure may be lost, appears as columns of text
            - Multi-column: Reading order may be incorrect
            - Lists: Usually preserved if simple

            For production use with complex PDFs, consider pdfplumber or
            Adobe Extract API. For certification docs (mostly simple layouts),
            pypdf is sufficient.

        Args:
            file_path: Path to PDF file

        Returns:
            Dictionary containing:
                - content: Extracted text (str)
                - metadata: Document information dict with:
                    - source: File path (str)
                    - type: 'pdf'
                    - pages: Page count (int)
                    - characters: Character count (int)
                    - page_boundaries: List of (page_num, start_pos, end_pos) tuples
                    - extraction_method: 'pypdf'

        Raises:
            FileNotFoundError: If PDF file doesn't exist
            ImportError: If pypdf is not installed
            Exception: If PDF processing fails

        Example:
            >>> loader = PDFLoader()
            >>> doc = loader.load(Path('data/raw/exam-guide.pdf'))
            >>> doc['metadata']['page_boundaries']
            [(1, 0, 1234), (2, 1234, 2456), ...]
        """
        try:
            import pypdf
        except ImportError:
            raise ImportError("pypdf is required. Install with: pip install pypdf")

        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        logger.info(f"Processing PDF: {file_path}")

        try:
            with open(file_path, 'rb') as f:
                reader = pypdf.PdfReader(f)

                # Extract text with page tracking
                text = ""
                page_boundaries = []
                current_pos = 0

                for page_num, page in enumerate(reader.pages, start=1):
                    # Extract text (pypdf does best-effort for tables/columns)
                    page_text = page.extract_text() + "\n\n"

                    # Detect potential table/multi-column (many spaces)
                    if '   ' in page_text:  # 3+ spaces indicate columns
                        logger.debug(
                            f"Page {page_num} may contain tables or multi-column layout. "
                            f"Extraction may not preserve structure."
                        )

                    text += page_text

                    # Track page boundaries
                    start_pos = current_pos
                    end_pos = current_pos + len(page_text)
                    page_boundaries.append((page_num, start_pos, end_pos))

                    current_pos = end_pos

                logger.info(
                    f"Extracted {len(text)} characters from {len(reader.pages)} pages"
                )

                # Create and validate metadata with schema
                # Always use absolute path for consistent tracking across runs
                metadata = DocumentMetadata(
                    source=str(file_path.resolve()),
                    type='pdf',
                    pages=len(reader.pages),
                    characters=len(text),
                    page_boundaries=page_boundaries,
                    extraction_method='pypdf'
                )

                return {
                    'content': text,
                    'metadata': metadata.model_dump()
                }

        except Exception as e:
            logger.error(f"Failed to process PDF {file_path}: {e}")
            raise
