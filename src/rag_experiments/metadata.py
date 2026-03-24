"""Metadata schemas for RAG Experiments system.

This module defines the formal metadata structure used throughout the RAG pipeline.
The directory structure encodes much of this metadata naturally:
  - data/raw/exam/mla-c01/ → category='exam', exam_code='mla-c01'
  - data/raw/shared/service-docs/sagemaker/ → category='shared', service='sagemaker'

Schema Hierarchy:
1. DocumentMetadata - Extracted by document loaders (PDF, HTML)
2. SidecarMetadata - From .meta.json sidecar files
3. ChunkMetadata - Combined metadata for vector store chunks

Example:
    >>> from rag_experiments.metadata import ChunkMetadata
    >>> doc_meta = DocumentMetadata(
    ...     source="data/raw/exam/mla-c01/exam-guide.pdf",
    ...     type="pdf",
    ...     characters=50000,
    ...     pages=42
    ... )
    >>> chunk_meta = ChunkMetadata.from_sources(
    ...     document_meta=doc_meta,
    ...     sidecar_meta=None,
    ...     file_path=Path("data/raw/exam/mla-c01/exam-guide.pdf")
    ... )
"""

from pydantic import BaseModel, Field, field_validator, ConfigDict
from typing import List, Dict, Any, Optional, Literal, Tuple
from pathlib import Path
import json


class DocumentMetadata(BaseModel):
    """Metadata extracted by document loaders (PDF, HTML).

    This metadata comes directly from the document processing:
    - Source file path
    - Document type (pdf or html)
    - Content statistics (pages, characters)
    - Extraction details (page boundaries, extraction method)

    Fields:
        source: Source file path (absolute or relative)
        type: Document type ('pdf' or 'html')
        characters: Total character count in document
        pages: Number of pages (PDF only, optional for HTML)
        page_boundaries: Page boundaries for citation [(page, start, end), ...]
        extraction_method: Tool used for extraction (e.g., 'pypdf', 'BeautifulSoup')
    """

    source: str = Field(..., description="Source file path")
    type: Literal['pdf', 'html'] = Field(..., description="Document type")
    characters: int = Field(..., ge=0, description="Total character count")
    pages: Optional[int] = Field(default=None, ge=1, description="Number of pages (PDF only)")

    # PDF-specific fields
    page_boundaries: Optional[List[Tuple[int, int, int]]] = Field(
        default=None,
        description="Page boundaries for citation [(page_num, start_pos, end_pos), ...]"
    )
    extraction_method: Optional[str] = Field(
        default=None,
        description="Extraction tool used (e.g., 'pypdf', 'BeautifulSoup')"
    )

    # Pydantic v2 configuration
    model_config = ConfigDict(extra="allow")


class SidecarMetadata(BaseModel):
    """Metadata from .meta.json sidecar files.

    Sidecar files contain domain-specific metadata that travels with
    downloaded documents.

    Fields:
        name: Human-readable document name
        certifications: List of related category/tag codes
        provider: Content provider (aws, gcp, azure, etc.)
        source_url: Original download URL
        doc_type: Document type (exam_resource, whitepaper, service_doc, etc.)
        priority: Download priority (high, medium, low)
        note: Optional notes about the document
    """

    name: str = Field(..., description="Human-readable document name")
    certifications: List[str] = Field(
        ...,
        min_length=1,
        description="Related category/tag codes (e.g., ['MLA-C01', 'AIF-C01'])"
    )
    provider: str = Field(..., description="Content provider (aws, gcp, azure)")
    source_url: str = Field(..., description="Original download URL")
    doc_type: str = Field(
        ...,
        description="Document type (exam_resource, whitepaper, service_doc, etc.)"
    )
    priority: str = Field(
        default='medium',
        description="Download priority (high, medium, low)"
    )
    note: Optional[str] = Field(None, description="Optional notes")

    @field_validator('certifications')
    @classmethod
    def validate_certifications_not_empty(cls, v: List[str]) -> List[str]:
        """Ensure at least one certification is specified."""
        if not v:
            raise ValueError("At least one certification required")
        return v

    @field_validator('priority')
    @classmethod
    def validate_priority(cls, v: str) -> str:
        """Validate priority is one of the allowed values."""
        allowed = {'high', 'medium', 'low'}
        if v not in allowed:
            raise ValueError(f"Priority must be one of {allowed}, got: {v}")
        return v

    # Pydantic v2 configuration
    model_config = ConfigDict(extra="allow")


class ChunkMetadata(BaseModel):
    """Complete metadata for vector store chunks.

    This combines metadata from multiple sources:
    1. Document loader (source, type, pages, characters)
    2. Sidecar file (certifications, provider, source_url, doc_type)
    3. Directory structure (category, exam_code, service) - inferred from path
    4. Custom metadata (optional user-provided fields)

    The directory structure encoding:
    - data/raw/exam/mla-c01/ → category='exam', exam_code='mla-c01'
    - data/raw/shared/service-docs/sagemaker/ → category='shared', service='sagemaker'
    - data/raw/shared/other-docs/ → category='shared', service=None

    Note: certifications is stored as comma-separated string for ChromaDB
    compatibility (ChromaDB doesn't support list metadata values).

    Fields:
        source: Source file path
        type: Document type ('pdf' or 'html')
        characters: Total character count
        pages: Number of pages (optional)
        certifications: Comma-separated certification codes (for ChromaDB)
        provider: Content provider
        source_url: Original download URL
        doc_type: Document type
        priority: Download priority
        name: Document name
        category: Resource category ('exam' or 'shared')
        exam_code: Exam code (if category='exam')
        service: Service name (if under service-docs/)
        note: Optional notes
        page_boundaries: Page boundaries (PDF only)
        extraction_method: Extraction tool used
    """

    # Document loader fields
    source: str = Field(..., description="Source file path")
    type: Literal['pdf', 'html'] = Field(..., description="Document type")
    characters: int = Field(..., ge=0, description="Total character count")
    pages: Optional[int] = Field(None, ge=1, description="Number of pages")

    # Sidecar fields (certifications converted to comma-separated string)
    # Optional since not all documents have sidecar files
    certifications: str = Field(
        default="",
        description="Comma-separated certification codes (ChromaDB compatibility)"
    )
    provider: Optional[str] = Field(default=None, description="Content provider")
    source_url: Optional[str] = Field(default=None, description="Original download URL")
    doc_type: Optional[str] = Field(default=None, description="Document type")
    priority: str = Field(default='medium', description="Download priority")
    name: Optional[str] = Field(default=None, description="Document name")

    # Inferred from directory structure
    category: Literal['exam', 'shared'] = Field(
        default='shared',
        description="Resource category (exam-specific or shared)"
    )
    exam_code: Optional[str] = Field(
        default=None,
        description="Exam code (e.g., 'mla-c01') if category='exam'"
    )
    service: Optional[str] = Field(
        default=None,
        description="Service name (e.g., 'sagemaker') if under service-docs/"
    )

    # Optional fields
    note: Optional[str] = Field(default=None, description="Optional notes")
    page_boundaries: Optional[List[Tuple[int, int, int]]] = Field(
        default=None,
        description="Page boundaries for citation"
    )
    extraction_method: Optional[str] = Field(
        default=None,
        description="Extraction tool used"
    )

    # Smart re-indexing field
    indexed_at: Optional[float] = Field(
        default=None,
        description="Unix timestamp when chunk was indexed (for change detection)"
    )

    # Pydantic v2 configuration
    model_config = ConfigDict(extra="allow")

    @classmethod
    def from_sources(
        cls,
        document_meta: DocumentMetadata,
        sidecar_meta: Optional[SidecarMetadata],
        file_path: Path,
        custom_meta: Optional[Dict[str, Any]] = None
    ) -> "ChunkMetadata":
        """Merge metadata from all sources.

        Args:
            document_meta: Metadata from document loader
            sidecar_meta: Metadata from .meta.json sidecar (optional)
            file_path: Document file path (used to infer category/exam/service)
            custom_meta: User-provided custom metadata (optional)

        Returns:
            Complete chunk metadata ready for vector store
        """
        # Infer category, exam_code, service from path
        path_parts = Path(file_path).parts

        # Default values
        category: Literal['exam', 'shared'] = 'shared'
        exam_code: Optional[str] = None
        service: Optional[str] = None

        # Find category (exam or shared)
        if 'exam' in path_parts:
            category = 'exam'
            try:
                exam_idx = path_parts.index('exam')
                if exam_idx + 1 < len(path_parts):
                    exam_code = path_parts[exam_idx + 1]
            except (ValueError, IndexError):
                pass

        # Find service if under service-docs/
        if 'service-docs' in path_parts:
            try:
                service_idx = path_parts.index('service-docs')
                if service_idx + 1 < len(path_parts):
                    service = path_parts[service_idx + 1]
            except (ValueError, IndexError):
                pass

        # Generate boolean certification flags
        cert_flags: Dict[str, bool] = {}

        if sidecar_meta and sidecar_meta.certifications:
            for cert_code in sidecar_meta.certifications:
                if cert_code == 'all':
                    cert_flags['cert_all'] = True
                else:
                    cert_flags[f'cert_{cert_code}'] = True
        elif custom_meta and 'certifications' in custom_meta:
            certs = custom_meta['certifications']
            if isinstance(certs, list):
                for cert_code in certs:
                    if cert_code == 'all':
                        cert_flags['cert_all'] = True
                    else:
                        cert_flags[f'cert_{cert_code}'] = True
            else:
                cert_code = str(certs)
                if cert_code == 'all':
                    cert_flags['cert_all'] = True
                else:
                    cert_flags[f'cert_{cert_code}'] = True

        # Legacy: Keep certifications field empty (deprecated, use cert_* flags)
        certifications_str = ''

        # Merge all sources (priority: custom > sidecar > document)
        data: Dict[str, Any] = {
            **document_meta.model_dump(),
            **(sidecar_meta.model_dump() if sidecar_meta else {}),
            **(custom_meta or {}),
            **cert_flags,
            'certifications': certifications_str,
            'category': category,
            'exam_code': exam_code,
            'service': service,
        }

        return cls(**data)


# Validation helpers

def validate_sidecar_file(file_path: Path) -> SidecarMetadata:
    """Load and validate .meta.json sidecar file.

    Args:
        file_path: Path to .meta.json file

    Returns:
        Validated sidecar metadata

    Raises:
        ValidationError: If metadata is invalid
        FileNotFoundError: If file doesn't exist
        json.JSONDecodeError: If JSON is malformed
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Metadata sidecar not found: {file_path}")

    with open(file_path) as f:
        data = json.load(f)

    return SidecarMetadata(**data)


def validate_chunk_metadata(metadata: Dict[str, Any]) -> ChunkMetadata:
    """Validate chunk metadata before indexing.

    Args:
        metadata: Metadata dictionary

    Returns:
        Validated chunk metadata

    Raises:
        ValidationError: If metadata is invalid
    """
    return ChunkMetadata(**metadata)
