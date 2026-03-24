"""Qdrant vector store implementation.

This module provides vector storage using Qdrant for persistent storage
and similarity search.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    SparseVectorParams,
    HnswConfigDiff,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    SparseVector as QdrantSparseVector,
)
import numpy as np

from ..base import VectorStore
from ..defaults import DEFAULT_VECTORDB_PATH, DEFAULT_VECTORDB_COLLECTION

logger = logging.getLogger(__name__)


class QdrantVectorStore(VectorStore):
    """Qdrant-backed vector storage.

    Stores document chunks with their embeddings and metadata for similarity search.
    Supports both local file-based storage (development) and remote HTTP connections (production).

    Args:
        path: Directory for Qdrant storage (local file-based mode)
            (default from defaults.DEFAULT_VECTORDB_PATH)
        host: Qdrant server hostname (remote HTTP mode)
            If provided, uses HTTP client instead of file-based client
        port: Qdrant server port (default: 6333, only used with host)
        collection: Collection name
            (default from defaults.DEFAULT_VECTORDB_COLLECTION)
        embedding_dim: Dimension of embedding vectors (default: 1024 for E5-large-v2)

    Note:
        Default values imported from defaults.py (single source of truth).
        Users can override via config or constructor arguments.

    Example (Local file-based):
        >>> store = QdrantVectorStore(path="data/qdrant_db")
        >>> # or just: store = QdrantVectorStore()  # uses default path

    Example (Remote HTTP):
        >>> store = QdrantVectorStore(host="localhost", port=6333, collection="docs")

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
        port: int = 6333,
        grpc_port: Optional[int] = None,
        prefer_grpc: bool = False,
        collection: str = DEFAULT_VECTORDB_COLLECTION,
        embedding_dim: int = 1024,
        hnsw_ef_construction: Optional[int] = None,
        hnsw_m: Optional[int] = None,
        enable_sparse: bool = False,
    ):
        """Initialize Qdrant client and collection.

        Uses HTTP client if host is provided, otherwise uses file-based client.
        Optionally enables gRPC for improved performance.

        When enable_sparse=True, creates a hybrid collection with named vectors:
        - "dense": Standard embedding vectors (cosine similarity)
        - "bm25": Sparse vectors for keyword-based BM25 retrieval

        This enables hybrid search by querying both vector spaces independently
        and fusing results in Python with alpha-weighted score blending.

        Args:
            path: Directory for Qdrant storage (file-based mode)
            host: Qdrant server hostname (remote mode)
            port: Qdrant HTTP port (default: 6333)
            grpc_port: Qdrant gRPC port (default: None, set to 6334 to enable)
            prefer_grpc: If True and grpc_port is set, prefer gRPC over HTTP
            collection: Collection name
            embedding_dim: Embedding dimension
            hnsw_ef_construction: HNSW ef_construction parameter (default: Qdrant default)
            hnsw_m: HNSW M parameter (default: Qdrant default)
            enable_sparse: If True, create hybrid collection with sparse vectors
        """
        logger.info("=" * 70)
        logger.info("VECTOR STORE INITIALIZATION (Runtime Verification)")
        logger.info("=" * 70)
        logger.info("Type: Qdrant")

        self.collection_name = collection
        self.embedding_dim = embedding_dim
        self.hnsw_ef_construction = hnsw_ef_construction
        self.hnsw_m = hnsw_m
        self.enable_sparse = enable_sparse

        # Determine which client to use
        if host:
            # Remote client (production/Kubernetes)
            if grpc_port and prefer_grpc:
                logger.info("Mode: gRPC + HTTP Client (gRPC preferred)")
                logger.info(f"HTTP: {host}:{port}")
                logger.info(f"gRPC: {host}:{grpc_port}")
                self.client = QdrantClient(
                    host=host,
                    port=port,
                    grpc_port=grpc_port,
                    prefer_grpc=True
                )
            else:
                logger.info("Mode: HTTP Client")
                logger.info(f"Host: {host}:{port}")
                self.client = QdrantClient(host=host, port=port)
            self.path = None
        else:
            # Local file-based client (development)
            if path is None:
                path = DEFAULT_VECTORDB_PATH
            self.path = Path(path)
            logger.info("Mode: File-based (Persistent)")
            logger.info(f"Persist directory: {self.path}")
            self.client = QdrantClient(path=str(self.path))

        # Get or create collection
        logger.info(f"Collection name: {collection}")

        # Check if collection exists
        collections = self.client.get_collections().collections
        collection_exists = any(c.name == collection for c in collections)

        if not collection_exists:
            # Build vectors config: named vectors for hybrid, flat for dense-only
            if enable_sparse:
                vectors_config = {
                    "dense": VectorParams(
                        size=embedding_dim, distance=Distance.COSINE
                    )
                }
                sparse_vectors_config = {"bm25": SparseVectorParams()}
                logger.info("Hybrid mode: named vectors (dense + bm25 sparse)")
            else:
                vectors_config = VectorParams(
                    size=embedding_dim, distance=Distance.COSINE
                )
                sparse_vectors_config = None

            create_kwargs: Dict[str, Any] = {
                "collection_name": collection,
                "vectors_config": vectors_config,
            }
            if sparse_vectors_config is not None:
                create_kwargs["sparse_vectors_config"] = sparse_vectors_config

            # Add HNSW config if parameters are specified
            if hnsw_ef_construction is not None or hnsw_m is not None:
                hnsw_kwargs: Dict[str, Any] = {}
                if hnsw_ef_construction is not None:
                    hnsw_kwargs["ef_construct"] = hnsw_ef_construction
                if hnsw_m is not None:
                    hnsw_kwargs["m"] = hnsw_m
                create_kwargs["hnsw_config"] = HnswConfigDiff(**hnsw_kwargs)
                logger.info(
                    f"HNSW config: ef_construction={hnsw_ef_construction}, "
                    f"m={hnsw_m}"
                )
            self.client.create_collection(**create_kwargs)
            logger.info(f"Created new collection '{collection}'")

        # Report collection stats
        count = self.client.count(collection_name=collection).count
        logger.info(f"Collection status: {count} documents")
        logger.info("=" * 70)

    def _generate_id(self, chunk: Dict[str, Any], index: int) -> str:
        """Generate unique UUID for chunk.

        Uses source file + chunk_id to generate a stable, deterministic UUID.
        Both source and chunk_id are required metadata fields set by the
        document processing pipeline.

        Args:
            chunk: Chunk dictionary with metadata
            index: DEPRECATED - Kept for backwards compatibility but not used.
                   Pipeline must always provide chunk_id in metadata.

        Returns:
            Unique UUID string (stable across runs for same chunk)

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

        # Create stable UUID from source + chunk_id using UUID5
        # This ensures same chunk gets same UUID across runs
        # Use a custom namespace UUID for this application
        namespace = uuid.UUID('6ba7b810-9dad-11d1-80b4-00c04fd430c8')  # Standard DNS namespace
        unique_name = f"{source}::{chunk_id}"
        return str(uuid.uuid5(namespace, unique_name))

    def add(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: np.ndarray,
        batch_size: int = 50,
        sparse_vectors: Optional[List] = None,
    ) -> None:
        """Add chunks with embeddings (and optional sparse vectors) to vector store.

        Args:
            chunks: List of chunk dictionaries (must have 'content' and 'metadata')
            embeddings: Numpy array of embeddings with shape (len(chunks), embedding_dim)
            batch_size: Number of chunks per batch (default: 50 for stability)
            sparse_vectors: Optional list of Qdrant SparseVector objects for BM25.
                Only used when enable_sparse=True (hybrid collection).

        Raises:
            ValueError: If chunks and embeddings have different lengths,
                or if sparse_vectors is provided with wrong length.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunks ({len(chunks)}) and embeddings ({len(embeddings)}) "
                f"must have same length"
            )

        if sparse_vectors is not None and len(sparse_vectors) != len(chunks):
            raise ValueError(
                f"sparse_vectors ({len(sparse_vectors)}) must have same length "
                f"as chunks ({len(chunks)})"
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
            batch_embeddings = embeddings[i:i + batch_size]
            batch_sparse = (
                sparse_vectors[i:i + batch_size] if sparse_vectors else None
            )

            # Prepare points for Qdrant
            points = []
            for j, (chunk, embedding) in enumerate(zip(batch_chunks, batch_embeddings)):
                point_id = self._generate_id(chunk, i + j)
                payload = {
                    'content': chunk['content'],
                    **chunk.get('metadata', {})
                }

                # Build vector payload: named vectors for hybrid, flat for dense-only
                if self.enable_sparse:
                    vector: Any = {"dense": embedding.tolist()}
                    if batch_sparse is not None:
                        vector["bm25"] = batch_sparse[j]
                else:
                    vector = embedding.tolist()

                points.append(PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload
                ))

            logger.info(f"  Adding batch {batch_num}/{num_batches} ({len(points)} chunks)")

            # Add to collection
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )

            total_added += len(points)

        logger.info(
            f"Successfully added {total_added} chunks. "
            f"Collection now has {self.count()} documents"
        )

    def _translate_chromadb_filter(self, filters: Dict[str, Any]) -> Filter:
        """Translate ChromaDB filter format to Qdrant Filter format.

        ChromaDB uses MongoDB-style operators ($or, $and) while Qdrant uses
        Filter objects with must/should/must_not conditions.

        Args:
            filters: ChromaDB-style filter dictionary

        Returns:
            Qdrant Filter object

        Examples:
            ChromaDB: {'$or': [{'cert_all': True}, {'cert_SAA-C03': True}]}
            Qdrant: Filter(should=[
                FieldCondition(key="cert_all", match=MatchValue(value=True)),
                FieldCondition(key="cert_SAA-C03", match=MatchValue(value=True))
            ])

            ChromaDB: {'certification': 'MLA-C01'}
            Qdrant: Filter(must=[
                FieldCondition(key="certification", match=MatchValue(value="MLA-C01"))
            ])
        """
        # Handle $or operator
        if '$or' in filters:
            conditions = []
            for condition in filters['$or']:
                # Each condition should be a simple key-value pair
                for key, value in condition.items():
                    conditions.append(
                        FieldCondition(
                            key=key,
                            match=MatchValue(value=value)
                        )
                    )
            return Filter(should=conditions)

        # Handle $and operator
        elif '$and' in filters:
            conditions = []
            for condition in filters['$and']:
                # Each condition should be a simple key-value pair
                for key, value in condition.items():
                    conditions.append(
                        FieldCondition(
                            key=key,
                            match=MatchValue(value=value)
                        )
                    )
            return Filter(must=conditions)

        # Handle simple key-value pairs (implicit AND)
        else:
            conditions = []
            for key, value in filters.items():
                conditions.append(
                    FieldCondition(
                        key=key,
                        match=MatchValue(value=value)
                    )
                )
            return Filter(must=conditions)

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
            filters: Optional metadata filters in ChromaDB format
                     (e.g., {'$or': [{'cert_all': True}, {'cert_SAA-C03': True}]})

        Returns:
            List of result dictionaries containing:
                - content: Chunk text
                - metadata: Chunk metadata
                - distance: Similarity distance (lower = more similar)
                - id: Chunk ID

        Example:
            >>> query_emb = np.array([0.1, 0.2, ...])
            >>> # Simple filter
            >>> results = store.query(query_emb, k=3, filters={'category': 'tutorial'})
            >>> # OR filter (ChromaDB format)
            >>> results = store.query(query_emb, k=3,
            ...     filters={'$or': [{'cert_all': True}, {'cert_SAA-C03': True}]})
        """
        logger.info(f"Querying with embedding (k={k})")

        # Convert numpy array to list for Qdrant
        query_embedding_list = query_embedding.tolist()

        # Build filter if provided (translate ChromaDB format to Qdrant)
        qdrant_filter = None
        if filters:
            qdrant_filter = self._translate_chromadb_filter(filters)
            logger.debug(f"Translated filter: {qdrant_filter}")

        # Query Qdrant using query_points API (replaces deprecated search).
        # For hybrid collections, specify the "dense" named vector space.
        query_kwargs: Dict[str, Any] = {
            "collection_name": self.collection_name,
            "query": query_embedding_list,
            "limit": k,
        }
        if qdrant_filter:
            query_kwargs["query_filter"] = qdrant_filter
        if self.enable_sparse:
            query_kwargs["using"] = "dense"

        results = self.client.query_points(**query_kwargs).points

        # Format results to match ChromaDB interface
        formatted_results = []
        for hit in results:
            payload = hit.payload
            # Extract content from payload
            content = payload.pop('content', '')
            # Remaining payload is metadata
            metadata = payload

            formatted_results.append({
                'content': content,
                'metadata': metadata,
                'distance': hit.score,  # Qdrant returns similarity score (higher = more similar)
                'id': str(hit.id)
            })

        logger.info(f"Found {len(formatted_results)} results")

        return formatted_results

    def query_sparse(
        self,
        sparse_vector: "QdrantSparseVector",
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve similar chunks using sparse (BM25) vector search.

        Queries the "bm25" named vector space in a hybrid collection.
        The sparse vector is typically produced by BM25SparseEncoder.encode_query().

        Args:
            sparse_vector: Qdrant SparseVector (indices + values from BM25).
            k: Number of results to return (default: 5).
            filters: Optional metadata filters in ChromaDB format.

        Returns:
            List of result dicts with content, metadata, distance, id.
        """
        logger.info(f"Sparse query (k={k})")

        qdrant_filter = None
        if filters:
            qdrant_filter = self._translate_chromadb_filter(filters)

        query_kwargs: Dict[str, Any] = {
            "collection_name": self.collection_name,
            "query": sparse_vector,
            "using": "bm25",
            "limit": k,
        }
        if qdrant_filter:
            query_kwargs["query_filter"] = qdrant_filter

        results = self.client.query_points(**query_kwargs).points

        formatted_results = []
        for hit in results:
            payload = dict(hit.payload)
            content = payload.pop("content", "")
            formatted_results.append({
                "content": content,
                "metadata": payload,
                "distance": hit.score,
                "id": str(hit.id),
            })

        logger.info(f"Sparse query returned {len(formatted_results)} results")
        return formatted_results

    def delete_by_source(self, source_path: str) -> int:
        """Delete all chunks from a specific source document.

        Args:
            source_path: Path to source document (matches metadata['source'])

        Returns:
            Number of chunks deleted
        """
        logger.info(f"Deleting chunks from source: {source_path}")

        # Use scroll to get all points with this source
        # Then delete them
        scroll_filter = Filter(
            must=[
                FieldCondition(
                    key="source",
                    match=MatchValue(value=source_path)
                )
            ]
        )

        # Scroll through all matching points to collect IDs
        point_ids = []
        offset = None
        while True:
            scroll_result = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=scroll_filter,
                limit=100,
                offset=offset,
                with_payload=False,
                with_vectors=False
            )

            points, offset = scroll_result

            if not points:
                break

            point_ids.extend([point.id for point in points])

            if offset is None:
                break

        if not point_ids:
            logger.info(f"No chunks found for source: {source_path}")
            return 0

        # Delete all collected points
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=point_ids
        )

        deleted_count = len(point_ids)
        logger.info(f"Deleted {deleted_count} chunks from {source_path}")

        return deleted_count

    def reset(self) -> None:
        """Delete all documents from collection (use with caution!)."""
        logger.warning(f"Resetting collection '{self.collection_name}'")

        # Delete collection
        self.client.delete_collection(collection_name=self.collection_name)

        # Recreate empty collection with same config (preserving hybrid mode)
        if self.enable_sparse:
            vectors_config: Any = {
                "dense": VectorParams(
                    size=self.embedding_dim, distance=Distance.COSINE
                )
            }
            sparse_vectors_config = {"bm25": SparseVectorParams()}
        else:
            vectors_config = VectorParams(
                size=self.embedding_dim, distance=Distance.COSINE
            )
            sparse_vectors_config = None

        create_kwargs: Dict[str, Any] = {
            "collection_name": self.collection_name,
            "vectors_config": vectors_config,
        }
        if sparse_vectors_config is not None:
            create_kwargs["sparse_vectors_config"] = sparse_vectors_config
        if self.hnsw_ef_construction is not None or self.hnsw_m is not None:
            hnsw_kwargs: Dict[str, Any] = {}
            if self.hnsw_ef_construction is not None:
                hnsw_kwargs["ef_construct"] = self.hnsw_ef_construction
            if self.hnsw_m is not None:
                hnsw_kwargs["m"] = self.hnsw_m
            create_kwargs["hnsw_config"] = HnswConfigDiff(**hnsw_kwargs)
        self.client.create_collection(**create_kwargs)

        logger.info("Collection reset complete")

    def count(self) -> int:
        """Get total number of documents in collection."""
        return self.client.count(collection_name=self.collection_name).count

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
        # Scroll through all points in collection
        all_metadata = []
        offset = None

        while True:
            scroll_result = self.client.scroll(
                collection_name=self.collection_name,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )

            points, offset = scroll_result

            if not points:
                break

            # Extract metadata from each point
            for point in points:
                payload = dict(point.payload)
                # Remove content field as we only want metadata
                payload.pop('content', None)
                all_metadata.append(payload)

            if offset is None:
                break

        return all_metadata

    def close(self) -> None:
        """Close the Qdrant client connection and flush data to disk.

        This method ensures that all pending operations are completed and
        buffered data is flushed to disk before closing the connection.
        This is critical when using file-based embedded mode to ensure
        segment files are properly written.

        Should be called when done with the vectorstore, especially before
        process termination to avoid data loss.

        Example:
            >>> store = QdrantVectorStore(path="data/qdrant_db")
            >>> # ... perform operations ...
            >>> store.close()  # Flush and close before exit
        """
        logger.info("Closing Qdrant client and flushing data to disk...")
        try:
            # Close the client connection
            # This ensures WAL is flushed and segment files are written
            self.client.close()
            logger.info("Qdrant client closed successfully")
        except Exception as e:
            logger.warning(f"Error closing Qdrant client: {e}")
            # Don't raise - best effort cleanup
