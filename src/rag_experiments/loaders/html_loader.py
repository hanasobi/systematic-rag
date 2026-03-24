"""HTML document loader implementation.

This module provides HTML text extraction using BeautifulSoup4.
Extracts clean text while preserving code blocks and structure.
"""

from pathlib import Path
from typing import Dict, Any
import logging
import re

from ..base import DocumentLoader
from ..metadata import DocumentMetadata

logger = logging.getLogger(__name__)


class HTMLLoader(DocumentLoader):
    """HTML document loader using BeautifulSoup4.

    Extracts text from HTML files for indexing and search.
    Removes scripts, styles, navigation while preserving content structure.

    Example:
        >>> loader = HTMLLoader()
        >>> doc = loader.load(Path('sagemaker-docs.html'))
        >>> doc['content']  # Extracted text
        >>> doc['metadata']['type']  # 'html'
    """

    def load(self, file_path: Path) -> Dict[str, Any]:
        """Extract text from HTML file.

        Args:
            file_path: Path to HTML file

        Returns:
            Dictionary containing:
                - content: Extracted text (str)
                - metadata: Document information dict with:
                    - source: File path (str)
                    - type: 'html'
                    - characters: Character count (int)

        Raises:
            FileNotFoundError: If HTML file doesn't exist
            ImportError: If BeautifulSoup4 is not installed

        Example:
            >>> loader = HTMLLoader()
            >>> doc = loader.load(Path('data/raw/docs.html'))
            >>> doc
            {
                'content': 'Amazon SageMaker is...',
                'metadata': {
                    'source': 'data/raw/docs.html',
                    'type': 'html',
                    'characters': 12345
                }
            }
        """
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            raise ImportError(
                "BeautifulSoup4 is required. Install with: pip install beautifulsoup4"
            )

        if not file_path.exists():
            raise FileNotFoundError(f"HTML file not found: {file_path}")

        logger.info(f"Processing HTML: {file_path}")

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                html_content = f.read()

            soup = BeautifulSoup(html_content, 'lxml')

            # Remove script and style tags
            for element in soup.find_all(['script', 'style']):
                element.decompose()

            # Extract text while preserving some structure
            # Get text with newlines preserved
            text = soup.get_text(separator='\n', strip=True)

            # Clean up excessive newlines
            text = re.sub(r'\n{3,}', '\n\n', text)

            logger.info(f"Extracted {len(text)} characters from HTML")

            # Create and validate metadata with schema
            # Always use absolute path for consistent tracking across runs
            metadata = DocumentMetadata(
                source=str(file_path.resolve()),
                type='html',
                characters=len(text),
                extraction_method='BeautifulSoup4'
            )

            return {
                'content': text,
                'metadata': metadata.model_dump()
            }

        except Exception as e:
            logger.error(f"Failed to process HTML {file_path}: {e}")
            raise
