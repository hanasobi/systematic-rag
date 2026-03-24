"""RAG Engine - integrates all components with dependency injection.

This module provides the main RAG engine that coordinates:
- Document processing (PDF extraction)
- Chunking (pluggable strategies)
- Embedding generation (pluggable strategies)
- Vector storage (pluggable backends)
- Metadata management (.meta.json sidecars)

Uses Strategy pattern for all major components via dependency injection.
"""

from pathlib import Path
from typing import Dict, Any, List, Optional, Union, Tuple
import json
import logging
from logging.handlers import RotatingFileHandler
import time
import os

from pydantic import ValidationError

from .base import Embedder, Chunker, VectorStore, DocumentLoader
from .loaders import PDFLoader, HTMLLoader
from .metadata import DocumentMetadata, SidecarMetadata, ChunkMetadata

logger = logging.getLogger(__name__)


def _setup_file_logging() -> None:
    """Setup rotating file handler with configurable log level.

    Log level controlled by LOG_LEVEL environment variable:
    - LOG_LEVEL=DEBUG   - Detailed debugging (development)
    - LOG_LEVEL=INFO    - Normal operations (default)
    - LOG_LEVEL=WARNING - Only warnings/errors (production)
    - LOG_LEVEL=ERROR   - Only errors (minimal)

    Creates logs/rag_operations.log with:
    - 10MB max file size
    - 3 backup files (rag_operations.log.1, .2, .3)
    - Total max: 40MB
    - Automatic rotation and cleanup

    This is called once when module is imported.

    Example:
        $ LOG_LEVEL=DEBUG python scripts/index_documents.py
        $ LOG_LEVEL=WARNING python scripts/index_documents.py
    """
    log_dir = Path('logs')
    log_dir.mkdir(exist_ok=True)

    handler = RotatingFileHandler(
        log_dir / 'rag_operations.log',
        maxBytes=10_000_000,  # 10MB
        backupCount=3,
        encoding='utf-8'
    )

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    handler.setFormatter(formatter)

    # Get log level from environment (default: INFO)
    log_level_name = os.getenv('LOG_LEVEL', 'INFO').upper()
    log_level = getattr(logging, log_level_name, logging.INFO)

    if not any(isinstance(h, RotatingFileHandler) for h in logger.handlers):
        logger.addHandler(handler)
        logger.setLevel(log_level)

    logger.debug(f"File logging initialized at {log_level_name} level")


# Setup logging when module loads
_setup_file_logging()


class RAGEngine:
    """Main RAG engine with dependency injection.

    Coordinates all components using injected strategies (Strategy pattern).
    All components are swappable at runtime.

    Args:
        embedder: Any Embedder implementation
        chunker: Any Chunker implementation
        vectorstore: Any VectorStore implementation

    Example:
        >>> from rag_experiments import RAGEngine
        >>> from rag_experiments.embedders import BGEEmbedder
        >>> from rag_experiments.chunkers import RecursiveChunker
        >>> from rag_experiments.vectorstores import ChromaVectorStore
        >>>
        >>> rag = RAGEngine(
        ...     embedder=BGEEmbedder(),
        ...     chunker=RecursiveChunker(chunk_size=512),
        ...     vectorstore=ChromaVectorStore()
        ... )
        >>> rag.index_document('data/raw/exam-guide.pdf')
        >>> results = rag.retrieve("What is SageMaker?", k=5)
    """

    def __init__(
        self,
        embedder: Embedder,
        chunker: Chunker,
        vectorstore: VectorStore
    ):
        """Initialize RAG engine with injected strategies."""
        self.embedder = embedder
        self.chunker = chunker
        self.vectorstore = vectorstore

        # VERIFICATION: Log actual runtime configuration
        logger.info("=" * 70)
        logger.info("RAG ENGINE CONFIGURATION (Runtime Verification)")
        logger.info("=" * 70)
        logger.info(f"Embedder: {embedder.__class__.__name__}")
        logger.info(f"  Model: {getattr(embedder, 'model_name', 'N/A')}")
        if hasattr(embedder, 'model'):
            dim_func = getattr(embedder.model, 'get_sentence_embedding_dimension', None)
            if dim_func:
                logger.info(f"  Dimension: {dim_func()}")
            logger.info(f"  Device: {getattr(embedder.model, 'device', 'N/A')}")
        logger.info(f"Chunker: {chunker.__class__.__name__}")
        logger.info(f"  Chunk size: {getattr(chunker, 'chunk_size', 'N/A')}")
        logger.info(f"  Overlap: {getattr(chunker, 'chunk_overlap', 'N/A')}")
        logger.info(f"Vector Store: {vectorstore.__class__.__name__}")
        if hasattr(vectorstore, 'path') and vectorstore.path:
            logger.info(f"  Path: {vectorstore.path}")
        logger.info(f"  Collection: {getattr(vectorstore, 'collection_name', 'N/A')}")
        logger.info("=" * 70)

    def _load_metadata_sidecar(self, file_path: Path) -> Optional[SidecarMetadata]:
        """Load and validate .meta.json sidecar if it exists.

        Metadata sidecars contain domain-specific metadata for documents.

        Args:
            file_path: Path to document file

        Returns:
            Validated SidecarMetadata, or None if no sidecar exists or validation fails
        """
        # Construct sidecar path: file.pdf -> file.pdf.meta.json
        sidecar_path = file_path.with_suffix(file_path.suffix + '.meta.json')

        if not sidecar_path.exists():
            logger.debug(f"No metadata sidecar found: {sidecar_path}")
            return None

        try:
            with open(sidecar_path, 'r') as f:
                data = json.load(f)
                # Validate with Pydantic schema
                sidecar_meta = SidecarMetadata(**data)
                logger.debug(f"Loaded and validated metadata sidecar: {sidecar_path}")
                return sidecar_meta
        except ValidationError as e:
            logger.error(f"Invalid metadata in sidecar {sidecar_path}: {e}")
            return None
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse metadata sidecar {sidecar_path}: {e}")
            return None
        except IOError as e:
            logger.warning(f"Failed to read metadata sidecar {sidecar_path}: {e}")
            return None

    def index_document(
        self,
        file_path: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Index a document into the vector store.

        Process: Document -> text -> chunks -> embeddings -> vector store

        Metadata flow:
        1. Load .meta.json sidecar (domain metadata)
        2. Extract document metadata (source, pages, type)
        3. Merge with custom metadata parameter
        4. Propagate to all chunks

        Args:
            file_path: Path to document (PDF, HTML, HTM supported)
            metadata: Optional additional metadata to add

        Returns:
            Dictionary with indexing statistics:
                - chunks: Number of chunks created
                - source: Source file path

        Raises:
            ValueError: If file type not supported (.pdf, .html, .htm only)
            FileNotFoundError: If file doesn't exist
        """
        path = Path(file_path)

        try:
            # Log start
            logger.info(f"Starting indexing: {path.name}")

            if not path.exists():
                logger.error(f"File not found: {path}", exc_info=False)
                raise FileNotFoundError(f"File not found: {path}")

            # 1. Load metadata sidecar
            sidecar_metadata = self._load_metadata_sidecar(path)

            # 2. Load document using appropriate loader
            loader: DocumentLoader
            if path.suffix.lower() == '.pdf':
                loader = PDFLoader()
            elif path.suffix.lower() in ['.html', '.htm']:
                loader = HTMLLoader()
            else:
                logger.error(
                    f"Unsupported file type: {path.suffix} for {path.name}",
                    exc_info=False
                )
                raise ValueError(
                    f"Unsupported file type: {path.suffix}. "
                    f"Supported types: .pdf, .html, .htm"
                )

            doc = loader.load(path)

            # 3. Validate document metadata with schema
            try:
                doc_meta = DocumentMetadata(**doc['metadata'])
            except ValidationError as e:
                logger.error(
                    f"Validation failed for {path.name}: Invalid document metadata: {e}",
                    exc_info=False
                )
                raise ValueError(f"Document metadata validation failed: {e}")

            # 4. Convert list values in custom metadata to comma-separated strings
            # ChromaDB only supports str, int, float, bool metadata values
            if metadata:
                converted_metadata = {}
                for key, value in metadata.items():
                    if isinstance(value, list):
                        converted_metadata[key] = ','.join(str(v) for v in value)
                        logger.debug(
                            f"Converted list metadata '{key}' to string: "
                            f"{converted_metadata[key]}"
                        )
                    else:
                        converted_metadata[key] = value
                metadata = converted_metadata

            # 5. Merge and validate all metadata sources using ChunkMetadata
            chunk_meta = ChunkMetadata.from_sources(
                document_meta=doc_meta,
                sidecar_meta=sidecar_metadata,
                file_path=path,
                custom_meta=metadata
            )

            # Convert to dict for chunker (exclude None values and incompatible fields)
            # page_boundaries is excluded because some stores don't support list metadata
            final_metadata = chunk_meta.model_dump(
                exclude_none=True,
                exclude={'page_boundaries'}
            )

            # Add indexed_at timestamp for change detection
            final_metadata['indexed_at'] = time.time()

            logger.debug(
                f"Final metadata (category={chunk_meta.category}, "
                f"exam_code={chunk_meta.exam_code}, service={chunk_meta.service})"
            )

            # 6. Chunk text using injected chunker
            chunks = self.chunker.chunk(
                doc['content'],
                metadata=final_metadata  # Pass merged metadata
            )

            logger.info(f"Created {len(chunks)} chunks")

            # 7. Generate embeddings (with cache)
            # Capture cache stats before embedding to track per-document cache performance
            # Only track if embedder supports caching (e.g., BGEEmbedder)
            if hasattr(self.embedder, '_cache_stats'):
                stats_before = {
                    'hits': self.embedder._cache_stats['hits'],  # type: ignore[attr-defined]
                    'misses': self.embedder._cache_stats['misses']  # type: ignore[attr-defined]
                }
            else:
                stats_before = None

            texts = [chunk['content'] for chunk in chunks]
            # Document embeddings for indexing
            embeddings = self.embedder.embed(texts, query_mode=False)

            # Calculate per-document cache statistics if available
            if stats_before is not None and hasattr(self.embedder, '_cache_stats'):
                stats_after = {
                    'hits': self.embedder._cache_stats['hits'],  # type: ignore[attr-defined]
                    'misses': self.embedder._cache_stats['misses']  # type: ignore[attr-defined]
                }
                doc_hits = stats_after['hits'] - stats_before['hits']
                doc_misses = stats_after['misses'] - stats_before['misses']
                doc_total = doc_hits + doc_misses

                if doc_total > 0:
                    logger.info(
                        f"Generated {len(embeddings)} embeddings "
                        f"(cache: {doc_hits}/{doc_total} hits, "
                        f"{doc_hits/doc_total:.1%} hit rate)"
                    )
                else:
                    logger.info(f"Generated {len(embeddings)} embeddings")
            else:
                logger.info(f"Generated {len(embeddings)} embeddings")

            # 8. Add to vector store
            self.vectorstore.add(chunks, embeddings)

            chunk_count = len(chunks)

            # Log success with details
            logger.info(
                f"Successfully indexed {path.name}: "
                f"{chunk_count} chunks, {path.stat().st_size} bytes"
            )

            return {
                'chunks': chunk_count,
                'source': str(path)
            }

        except FileNotFoundError:
            # Already logged, just re-raise
            raise
        except ValueError:
            # Already logged (validation errors), just re-raise
            raise
        except Exception as e:
            # Unexpected errors - include full traceback
            logger.error(
                f"Unexpected error indexing {path.name}: {type(e).__name__}: {e}",
                exc_info=True
            )
            raise

    def update_document(
        self,
        file_path: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Update an existing document by replacing all its chunks.

        Performs atomic document update:
        1. Delete all existing chunks from this source
        2. Re-index document with new content

        This is safe because documents are either fully present or fully absent,
        never partially indexed. If re-indexing fails after deletion, the
        document is cleanly missing (not partially present with stale chunks).

        Args:
            file_path: Path to document (PDF, HTML, HTM supported)
            metadata: Optional additional metadata to add

        Returns:
            Dictionary with update statistics:
                - chunks_deleted: Number of old chunks removed
                - chunks_added: Number of new chunks added
                - source: Source file path

        Raises:
            ValueError: If file type not supported
            FileNotFoundError: If file doesn't exist

        Example:
            >>> result = rag.update_document("data/raw/exam-guide.pdf")
            >>> print(f"Updated: {result['chunks_deleted']} -> {result['chunks_added']} chunks")
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        logger.info(f"Updating document: {path.name}")

        # Step 1: Delete existing chunks for this source
        # Use absolute path for consistent source matching
        source_path = str(path.resolve())
        deleted_count = self.vectorstore.delete_by_source(source_path)

        logger.info(f"Deleted {deleted_count} existing chunks from {path.name}")

        # Step 2: Re-index document (uses existing index_document logic)
        try:
            result = self.index_document(file_path, metadata)
            chunks_added = result['chunks']

            logger.info(
                f"Successfully updated {path.name}: "
                f"{deleted_count} deleted -> {chunks_added} added"
            )

            return {
                'chunks_deleted': deleted_count,
                'chunks_added': chunks_added,
                'source': str(path)
            }

        except Exception as e:
            # Re-indexing failed after deletion
            # Document is now missing from vectorDB (safe failure mode)
            logger.error(
                f"Update failed for {path.name} after deleting {deleted_count} chunks: "
                f"{type(e).__name__}: {e}. Document chunks have been removed. "
                f"Retry the update to re-add the document.",
                exc_info=True
            )
            raise

    def retrieve(
        self,
        query: str,
        k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
        return_timing: bool = False
    ) -> Union[List[Dict[str, Any]], Tuple[List[Dict[str, Any]], Dict[str, float]]]:
        """Retrieve relevant chunks for a query with optional timing breakdown.

        Handles certification filtering with boolean flags:
        - Specific cert filter (e.g., 'SAA-C03') includes:
          1. Chunks with cert_SAA-C03: True
          2. Chunks with cert_all: True (shared resources)

        Args:
            query: Search query string
            k: Number of results to return (default: 5)
            filter_metadata: Optional metadata filters
                            (e.g., {'certifications': 'SAA-C03'})
            return_timing: If True, return (results, timing_dict) tuple
                          If False, return only results (default)

        Returns:
            If return_timing=False:
                List of result dictionaries:
                    - content: Chunk text
                    - metadata: Chunk metadata (includes source, cert_* flags, etc.)
                    - distance: Similarity distance (lower = more similar)
                    - id: Chunk ID

            If return_timing=True:
                Tuple of (results, timing) where timing is:
                    - embedding_ms: Time to generate query embedding (ms)
                    - search_ms: Time to search vector database (ms)
                    - total_ms: Total retrieval time (ms)

        Example:
            >>> results = rag.retrieve("What is SageMaker?", k=3)
            >>>
            >>> # Filter by certification
            >>> results = rag.retrieve(
            ...     "What is SageMaker?",
            ...     k=3,
            ...     filter_metadata={'certifications': 'SAA-C03'}
            ... )
            >>>
            >>> # Get timing breakdown
            >>> results, timing = rag.retrieve(
            ...     "What is SageMaker?",
            ...     k=3,
            ...     return_timing=True
            ... )
            >>> print(f"Embedding: {timing['embedding_ms']:.1f}ms")
            >>> print(f"Search: {timing['search_ms']:.1f}ms")
        """
        timing: Dict[str, float] = {}

        # Time: Query embedding generation
        embed_start = time.perf_counter()
        # Query embeddings for retrieval
        query_embedding = self.embedder.embed([query], query_mode=True)[0]
        timing['embedding_ms'] = (time.perf_counter() - embed_start) * 1000

        # Transform certification filter to OR query
        filters = filter_metadata.copy() if filter_metadata else {}

        if 'certifications' in filters:
            cert_code = filters.pop('certifications')

            # Build OR filter: cert_all OR cert_{code}
            # This ensures we get both shared resources and cert-specific docs
            cert_or_filter = {
                '$or': [
                    {'cert_all': True},           # Shared resources (certifications: ["all"])
                    {f'cert_{cert_code}': True}   # Specific certification resources
                ]
            }

            # Merge with any other filters
            if filters:
                # If there are other filters, combine them with AND logic
                filters = {'$and': [cert_or_filter, filters]}
            else:
                filters = cert_or_filter

        # Time: Vector database search
        search_start = time.perf_counter()
        results = self.vectorstore.query(
            query_embedding=query_embedding,
            k=k,
            filters=filters if filters else None
        )
        timing['search_ms'] = (time.perf_counter() - search_start) * 1000

        # Calculate total time
        timing['total_ms'] = timing['embedding_ms'] + timing['search_ms']

        if return_timing:
            return results, timing
        return results

    def count(self) -> int:
        """Get total number of chunks in vector store."""
        return self.vectorstore.count()

    def reset(self) -> None:
        """Reset vector store (delete all chunks)."""
        logger.warning("Resetting vector store...")
        self.vectorstore.reset()
        logger.info("Vector store reset complete")
