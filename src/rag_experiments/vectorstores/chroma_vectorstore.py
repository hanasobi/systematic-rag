"""ChromaDB vector store implementation.

This module provides vector storage using ChromaDB for persistent storage
and similarity search.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional, cast
import logging
import hashlib

import chromadb
import numpy as np

from ..base import VectorStore
from ..defaults import DEFAULT_VECTORDB_PATH, DEFAULT_VECTORDB_COLLECTION

logger = logging.getLogger(__name__)


class ChromaVectorStore(VectorStore):
    """ChromaDB-backed vector storage.

    Stores document chunks with their embeddings and metadata for similarity search.
    Supports both local file-based storage (development) and remote HTTP connections (production).

    Args:
        path: Directory for ChromaDB storage (local file-based mode)
            (default from defaults.DEFAULT_VECTORDB_PATH)
        host: ChromaDB server hostname (remote HTTP mode)
            If provided, uses HTTP client instead of file-based client
        port: ChromaDB server port (default: 8000, only used with host)
        collection: Collection name
            (default from defaults.DEFAULT_VECTORDB_COLLECTION)

    Note:
        Default values imported from defaults.py (single source of truth).
        Users can override via config or constructor arguments.

    Example (Local file-based):
        >>> store = ChromaVectorStore(path="data/chroma_db")
        >>> # or just: store = ChromaVectorStore()  # uses default path

    Example (Remote HTTP):
        >>> store = ChromaVectorStore(host="localhost", port=8000, collection="docs")

    Example (Usage - same API for both modes):
        >>> chunks = [{'content': 'text', 'metadata': {...}}]
        >>> embeddings = np.array([[0.1, 0.2, ...], ...])
        >>> store.add(chunks, embeddings)
        >>> query_emb = np.array([0.1, 0.2, ...])
        >>> results = store.query(query_emb, k=5)
    """

    def __init__(
        self,
        path: Optional[str] = None,
        host: Optional[str] = None,
        port: int = 8000,
        collection: str = DEFAULT_VECTORDB_COLLECTION
    ):
        """Initialize ChromaDB client and collection.

        Uses HTTP client if host is provided, otherwise uses file-based client.
        """
        logger.info("=" * 70)
        logger.info("VECTOR STORE INITIALIZATION (Runtime Verification)")
        logger.info("=" * 70)
        logger.info("Type: ChromaDB")

        self.collection_name = collection

        # Determine which client to use
        if host:
            # Remote HTTP client (production/Kubernetes)
            logger.info("Mode: HTTP Client")
            logger.info(f"Host: {host}:{port}")
            self.client = chromadb.HttpClient(host=host, port=port)
            self.path = None
        else:
            # Local file-based client (development)
            if path is None:
                path = DEFAULT_VECTORDB_PATH
            self.path = Path(path)
            logger.info("Mode: File-based (Persistent)")
            logger.info(f"Persist directory: {self.path}")
            self.client = chromadb.PersistentClient(path=str(self.path))

        # Get or create collection
        logger.info(f"Collection name: {collection}")
        self.collection = self.client.get_or_create_collection(
            name=collection,
            metadata={"description": "Document chunks for RAG experiments"}
        )

        # Report collection stats
        count = self.collection.count()
        logger.info(f"Collection status: {count} documents")
        logger.info("=" * 70)

    def _generate_id(self, chunk: Dict[str, Any], index: int) -> str:
        """Generate unique ID for chunk.

        Uses source file hash + chunk_id for stable, unique IDs across runs.
        Both source and chunk_id are required metadata fields set by the
        document processing pipeline.

        Args:
            chunk: Chunk dictionary with metadata
            index: DEPRECATED - Kept for backwards compatibility but not used.
                   Pipeline must always provide chunk_id in metadata.

        Returns:
            Unique string ID in format: {source_hash}_chunk_{chunk_id}

        Raises:
            ValueError: If chunk is missing required 'source' or 'chunk_id' metadata
        """
        metadata = chunk.get('metadata', {})

        # Validate required metadata - fail fast if missing
        if 'source' not in metadata:
            raise ValueError(
                "Chunk missing required 'source' metadata. "
                "This indicates a bug in the document processing pipeline. "
                f"Chunk content preview: {chunk.get('content', '')[:100]}"
            )

        if 'chunk_id' not in metadata:
            raise ValueError(
                "Chunk missing required 'chunk_id' metadata. "
                "This indicates a bug in the chunking process. "
                f"Source: {metadata.get('source', 'unknown')}"
            )

        source = metadata['source']
        chunk_id = metadata['chunk_id']

        # Create stable ID from source + chunk_id
        # Hash the source path to keep ID reasonable length
        source_hash = hashlib.md5(str(source).encode('utf-8')).hexdigest()[:8]
        return f"{source_hash}_chunk_{chunk_id}"

    def add(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: np.ndarray,
        batch_size: int = 50
    ) -> None:
        """Add chunks with embeddings to vector store.

        Args:
            chunks: List of chunk dictionaries (must have 'content' and 'metadata')
            embeddings: Numpy array of embeddings with shape (len(chunks), embedding_dim)
            batch_size: Number of chunks per batch (default: 50 for stability)

        Raises:
            ValueError: If chunks and embeddings have different lengths
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunks ({len(chunks)}) and embeddings ({len(embeddings)}) "
                f"must have same length"
            )

        if not chunks:
            logger.warning("No chunks to add")
            return

        logger.info(f"Adding {len(chunks)} chunks to collection '{self.collection_name}'")

        # Process in batches to avoid memory issues with large datasets
        total_added = 0
        num_batches = (len(chunks) + batch_size - 1) // batch_size

        for i in range(0, len(chunks), batch_size):
            batch_num = i // batch_size + 1
            batch_chunks = chunks[i:i + batch_size]

            # Convert only the batch embeddings to list (avoids large upfront conversion)
            batch_embeddings = embeddings[i:i + batch_size].tolist()

            # Prepare data for ChromaDB
            ids = [self._generate_id(chunk, i + j) for j, chunk in enumerate(batch_chunks)]
            documents = [chunk['content'] for chunk in batch_chunks]
            metadatas = [chunk.get('metadata', {}) for chunk in batch_chunks]

            logger.info(f"  Adding batch {batch_num}/{num_batches} ({len(batch_chunks)} chunks)")

            # Add to collection
            self.collection.add(
                ids=ids,
                embeddings=batch_embeddings,  # type: ignore[arg-type]
                documents=documents,
                metadatas=metadatas
            )

            total_added += len(batch_chunks)

        logger.info(
            f"Successfully added {total_added} chunks. "
            f"Collection now has {self.collection.count()} documents"
        )

    def query(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve similar chunks using semantic search.

        Args:
            query_embedding: Query embedding vector
            k: Number of results to return (default: 5)
            filters: Optional metadata filters (e.g., {'category': 'tutorial'})

        Returns:
            List of result dictionaries containing:
                - content: Chunk text
                - metadata: Chunk metadata
                - distance: Similarity distance (lower = more similar)
                - id: Chunk ID

        Example:
            >>> query_emb = np.array([0.1, 0.2, ...])
            >>> results = store.query(query_emb, k=3, filters={'category': 'tutorial'})
            >>> for r in results:
            ...     print(f"Distance: {r['distance']:.3f}")
            ...     print(f"Content: {r['content'][:100]}")
        """
        logger.info(f"Querying with embedding (k={k})")

        # Convert numpy array to list for ChromaDB
        query_embedding_list = query_embedding.tolist()

        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding_list],
            n_results=k,
            where=filters  # Metadata filtering
        )

        # Format results
        formatted_results = []
        for doc, meta, dist, id_ in zip(
            results['documents'][0],  # type: ignore[index]
            results['metadatas'][0],  # type: ignore[index]
            results['distances'][0],  # type: ignore[index]
            results['ids'][0]
        ):
            formatted_results.append({
                'content': doc,
                'metadata': meta,
                'distance': dist,
                'id': id_
            })

        logger.info(f"Found {len(formatted_results)} results")

        return formatted_results

    def delete_by_source(self, source_path: str) -> int:
        """Delete all chunks from a specific source document.

        Args:
            source_path: Path to source document (matches metadata['source'])

        Returns:
            Number of chunks deleted
        """
        logger.info(f"Deleting chunks from source: {source_path}")

        # Get all IDs for this source
        results = self.collection.get(
            where={"source": source_path}
        )

        if not results['ids']:
            logger.info(f"No chunks found for source: {source_path}")
            return 0

        # Delete all chunks from this source
        self.collection.delete(ids=results['ids'])

        deleted_count = len(results['ids'])
        logger.info(f"Deleted {deleted_count} chunks from {source_path}")

        return deleted_count

    def reset(self) -> None:
        """Delete all documents from collection (use with caution!)."""
        logger.warning(f"Resetting collection '{self.collection_name}'")
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "Document chunks for RAG experiments"}
        )
        logger.info("Collection reset complete")

    def count(self) -> int:
        """Get total number of documents in collection."""
        return self.collection.count()

    def get_all_metadata(self) -> List[Dict[str, Any]]:
        """Get metadata for all chunks in the vector store.

        This is used for change detection - querying the vectorDB to see
        what documents are currently indexed and when they were last indexed.

        Returns:
            List of metadata dictionaries, one per chunk.
            Returns empty list if collection is empty.

        Example:
            >>> all_meta = store.get_all_metadata()
            >>> sources = {meta['source'] for meta in all_meta}
            >>> print(f"Found {len(sources)} unique sources")
        """
        # Get all chunks from collection
        # ChromaDB's get() without filters returns all items
        results = self.collection.get(
            include=['metadatas']  # Only need metadata, not embeddings/documents
        )

        # ChromaDB returns {'ids': [...], 'metadatas': [...], ...}
        if not results['metadatas']:
            return []

        # Return list of metadata dictionaries
        # Cast from Mapping to Dict for compatibility
        return cast(List[Dict[str, Any]], results['metadatas'])
