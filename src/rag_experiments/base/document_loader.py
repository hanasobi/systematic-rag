"""Abstract base class for document loading strategies.

This module defines the interface that all document loader implementations must follow.
Enables Strategy pattern for different document types (PDF, HTML, DOCX, etc.).
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any


class DocumentLoader(ABC):
    """Abstract base class for document loading strategies.

    All document loader implementations must inherit from this class and implement
    the load() method. This ensures a consistent interface across different
    document formats.

    Example:
        >>> class PDFLoader(DocumentLoader):
        ...     def load(self, file_path):
        ...         # PDF-specific loading logic
        ...         return {'content': text, 'metadata': {...}}
        >>>
        >>> loader = PDFLoader()
        >>> doc = loader.load(Path('exam-guide.pdf'))
        >>> doc['content']  # Extracted text
    """

    @abstractmethod
    def load(self, file_path: Path) -> Dict[str, Any]:
        """Load and extract content from a document file.

        Args:
            file_path: Path to the document file to load

        Returns:
            Dictionary containing:
                - content: Extracted text content (str)
                - metadata: Dictionary with document information:
                    - source: File path (str)
                    - type: Document type (e.g., 'pdf', 'html')
                    - pages: Page count (int, if applicable)
                    - characters: Character count (int)

        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file format is not supported by this loader
        """
        pass
