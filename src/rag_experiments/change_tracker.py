"""Document change tracking using vectorDB as source of truth.

No external state file needed - queries vectorDB for indexed documents
and timestamps, builds in-memory index for fast lookups.

Example:
    >>> from rag_experiments import RAGEngine
    >>> from rag_experiments.change_tracker import ChangeTracker
    >>>
    >>> # Create RAG engine
    >>> rag = RAGEngine(embedder, chunker, vectorstore)
    >>>
    >>> # Track changes
    >>> tracker = ChangeTracker(vectorstore=rag.vectorstore)
    >>> changed = tracker.get_changed_documents([Path("doc1.pdf"), Path("doc2.pdf")])
    >>> print(f"{len(changed)} documents need updating")
    >>>
    >>> # Find orphaned documents
    >>> removed = tracker.get_removed_documents([Path("doc1.pdf")])
    >>> print(f"{len(removed)} documents removed from filesystem")
"""

import logging
from pathlib import Path
from typing import List, Dict, Optional

from .base import VectorStore

logger = logging.getLogger(__name__)


class ChangeTracker:
    """Track document changes by comparing filesystem with vectorDB.

    Uses vectorDB as single source of truth (no external state file).
    Builds in-memory index on first use for efficient lookups.

    Change detection logic:
    - New document: Not present in vectorDB
    - Modified document: File mtime > indexed_at timestamp
    - Unchanged document: File mtime <= indexed_at
    - Removed document: In vectorDB but not in current filesystem

    Args:
        vectorstore: VectorStore instance to query for indexed documents

    Example:
        >>> tracker = ChangeTracker(vectorstore)
        >>> # Get documents that need indexing/updating
        >>> changed = tracker.get_changed_documents([Path("doc1.pdf"), Path("doc2.pdf")])
        >>> for doc in changed:
        ...     rag.update_document(str(doc))
        >>>
        >>> # Get documents that were deleted
        >>> removed = tracker.get_removed_documents([Path("doc1.pdf")])
        >>> for source in removed:
        ...     vectorstore.delete_by_source(source)
    """

    def __init__(self, vectorstore: VectorStore):
        """Initialize change tracker with vectorstore.

        Args:
            vectorstore: VectorStore to query for indexed document metadata
        """
        self.vectorstore = vectorstore
        self._source_index: Optional[Dict[str, float]] = None  # {source: indexed_at}

    def _build_index(self) -> None:
        """Build in-memory index of sources from vectorDB.

        Queries vectorDB once and caches result for fast lookups.
        Call invalidate_cache() after indexing to force rebuild.

        The index maps source file paths to their indexed_at timestamps:
        {
            "/path/to/doc1.pdf": 1234567890.123,
            "/path/to/doc2.pdf": 1234567891.456
        }

        Note: All chunks from the same document have the same indexed_at,
        so we just use the first one we see for each source.
        """
        if self._source_index is not None:
            return  # Already built

        logger.info("Building source index from vectorDB...")

        # Query all metadata (one-time operation ~100ms)
        all_metadata = self.vectorstore.get_all_metadata()

        # Build index: {source: indexed_at}
        self._source_index = {}
        for meta in all_metadata:
            source = meta.get('source')
            if source and source not in self._source_index:
                # Use first indexed_at we see for this source
                # (all chunks from same doc have same timestamp)
                indexed_at = meta.get('indexed_at')
                if indexed_at is not None:
                    self._source_index[source] = indexed_at

        logger.info(f"Index built: {len(self._source_index)} indexed documents")

    def get_changed_documents(self, current_docs: List[Path]) -> List[Path]:
        """Identify new or modified documents.

        A document is considered changed if:
        - Not in vectorDB (new document) -> needs indexing
        - File mtime > indexed_at (modified after indexing) -> needs updating

        Args:
            current_docs: List of documents currently in filesystem

        Returns:
            List of documents that need indexing/updating

        Example:
            >>> docs = list(Path("data/raw").glob("**/*.pdf"))
            >>> changed = tracker.get_changed_documents(docs)
            >>> print(f"{len(changed)} documents need updating")
            >>> for doc in changed:
            ...     rag.update_document(str(doc))
        """
        self._build_index()  # Build index on first call
        assert self._source_index is not None  # _build_index ensures this

        changed = []

        for doc in current_docs:
            if not doc.exists():
                logger.warning(f"Document does not exist: {doc}")
                continue

            abs_path = str(doc.resolve())
            indexed_at = self._source_index.get(abs_path)
            current_mtime = doc.stat().st_mtime

            if indexed_at is None:
                # New document (not in vectorDB)
                logger.debug(f"New document: {doc.name}")
                changed.append(doc)
            elif current_mtime > indexed_at:
                # Modified (file is newer than indexed version)
                logger.debug(
                    f"Modified: {doc.name} "
                    f"(mtime {current_mtime:.2f} > indexed {indexed_at:.2f})"
                )
                changed.append(doc)
            else:
                logger.debug(f"Unchanged: {doc.name}")

        logger.info(
            f"Change detection: {len(changed)}/{len(current_docs)} documents changed"
        )
        return changed

    def get_removed_documents(self, current_docs: List[Path]) -> List[str]:
        """Identify documents in vectorDB but not in filesystem.

        These are documents that were indexed but have been deleted from data/raw/.
        Their chunks should be removed from vectorDB to keep it clean.

        Args:
            current_docs: List of documents currently in filesystem

        Returns:
            List of absolute paths to removed documents (for cleanup)

        Example:
            >>> docs = list(Path("data/raw").glob("**/*.pdf"))
            >>> removed = tracker.get_removed_documents(docs)
            >>> print(f"{len(removed)} orphaned documents")
            >>> for source in removed:
            ...     vectorstore.delete_by_source(source)
        """
        self._build_index()  # Build index on first call
        assert self._source_index is not None  # _build_index ensures this

        # Build set of current filesystem paths
        current_paths = {str(doc.resolve()) for doc in current_docs}

        # Get all indexed paths
        indexed_paths = set(self._source_index.keys())

        # Find paths in vectorDB but not in filesystem
        removed = indexed_paths - current_paths

        if removed:
            logger.info(f"Detected {len(removed)} removed documents")
            for path in removed:
                logger.debug(f"  Removed: {Path(path).name}")

        return list(removed)

    def invalidate_cache(self) -> None:
        """Invalidate the source index cache.

        Call this after indexing/updating documents to force rebuild on next check.
        This ensures the tracker picks up newly indexed documents.

        Example:
            >>> # Before indexing
            >>> changed = tracker.get_changed_documents(docs)  # doc.pdf is new
            >>>
            >>> # Index the document
            >>> rag.index_document(str(doc))
            >>>
            >>> # Invalidate cache to pick up changes
            >>> tracker.invalidate_cache()
            >>>
            >>> # Now check again
            >>> changed = tracker.get_changed_documents(docs)  # doc.pdf no longer new
        """
        logger.debug("Invalidating source index cache")
        self._source_index = None
