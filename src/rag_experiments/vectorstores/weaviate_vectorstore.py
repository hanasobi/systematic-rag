"""Weaviate vector store implementation.

This module provides vector storage using Weaviate for persistent storage
and similarity search.
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
import logging
import uuid

import weaviate
from weaviate.classes.config import Configure, Property, DataType, VectorDistances
from weaviate.classes.query import MetadataQuery
import numpy as np

from ..base import VectorStore
from ..defaults import DEFAULT_VECTORDB_COLLECTION

logger = logging.getLogger(__name__)


class WeaviateVectorStore(VectorStore):
    """Weaviate-backed vector storage.

    Stores document chunks with their embeddings and metadata for similarity search.
    Supports remote HTTP connections (server mode). Weaviate embedded mode is not
    recommended and not implemented.

    Args:
        path: Directory for Weaviate storage (NOT SUPPORTED - Weaviate embedded mode
            has limited features, always use server mode)
        host: Weaviate server hostname (required for server mode)
            Default: None (must be provided)
        port: Weaviate server port (default: 8080)
        collection: Collection name (default from defaults.DEFAULT_VECTORDB_COLLECTION)
            Will be converted to PascalCase for Weaviate class name
        embedding_dim: Dimension of embedding vectors (default: 1024 for E5-large-v2)

    Note:
        Unlike Qdrant/ChromaDB, Weaviate requires server mode (host + port).
        Default values imported from defaults.py (single source of truth).
        Collection name "docs" becomes class name "Docs" in Weaviate.

    Example (Remote HTTP - Kubernetes):
        >>> store = WeaviateVectorStore(
        ...     host="weaviate-server.default.svc.cluster.local",
        ...     port=8080,
        ...     collection="documents"
        ... )

    Example (Remote HTTP - Local):
        >>> store = WeaviateVectorStore(host="localhost", port=8080)

    Example (Usage - same API as Qdrant/ChromaDB):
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
        port: int = 8080,
        collection: str = DEFAULT_VECTORDB_COLLECTION,
        embedding_dim: int = 1024,
        grpc_port: Optional[int] = None,
        hnsw_ef_construction: Optional[int] = None,
        hnsw_m: Optional[int] = None,
    ):
        """Initialize Weaviate client and collection.

        Args:
            path: Not used (kept for interface compatibility)
            host: Weaviate server hostname (required)
            port: Weaviate HTTP port (default: 8080)
            collection: Collection name (default: "documents")
            embedding_dim: Embedding dimension (default: 1024)
            grpc_port: Optional gRPC port (default: 50051)
            hnsw_ef_construction: HNSW ef_construction parameter (default: Weaviate default)
            hnsw_m: HNSW max_connections/M parameter (default: Weaviate default)
        """
        logger.info("=" * 70)
        logger.info("VECTOR STORE INITIALIZATION (Runtime Verification)")
        logger.info("=" * 70)
        logger.info("Type: Weaviate")

        if host is None:
            raise ValueError(
                "Weaviate requires server mode (host must be provided). "
                "Embedded mode is not supported for Weaviate."
            )

        self.collection_name = collection
        self.embedding_dim = embedding_dim
        self.host = host
        self.port = port
        self.hnsw_ef_construction = hnsw_ef_construction
        self.hnsw_m = hnsw_m

        # Convert collection name to PascalCase class name (e.g., "aws" -> "Aws")
        self.class_name = self._get_class_name(collection)

        logger.info("Mode: HTTP Client (Server)")
        logger.info(f"Host: {host}:{port}")
        logger.info(f"Collection name: {collection}")
        logger.info(f"Weaviate class name: {self.class_name}")

        # Initialize Weaviate client
        # Use custom connection for HTTP + optional gRPC
        if grpc_port:
            self.client = weaviate.connect_to_custom(
                http_host=host,
                http_port=port,
                http_secure=False,
                grpc_host=host,
                grpc_port=grpc_port,
                grpc_secure=False
            )
        else:
            # HTTP only - skip gRPC initialization
            self.client = weaviate.connect_to_custom(
                http_host=host,
                http_port=port,
                http_secure=False,
                grpc_host=host,
                grpc_port=50051,  # Default Weaviate gRPC port
                grpc_secure=False,
                skip_init_checks=True  # Skip gRPC health check for HTTP-only usage
            )

        # Get or create collection
        try:
            # Check if collection (class) exists
            if self.client.collections.exists(self.class_name):
                logger.info(f"Collection '{self.class_name}' already exists")
                self.collection = self.client.collections.get(self.class_name)
            else:
                logger.info(f"Creating new collection '{self.class_name}'")
                self._create_schema()
                self.collection = self.client.collections.get(self.class_name)

            # Report collection stats (try to get count)
            try:
                # Weaviate doesn't have a simple count() method
                # We'll implement this in the count() method
                count = self.count()
                logger.info(f"Collection status: {count} documents")
            except Exception as e:
                logger.warning(f"Could not get document count: {e}")
                logger.info("Collection status: Unknown document count")

        except Exception as e:
            logger.error(f"Failed to initialize Weaviate collection: {e}")
            raise

        logger.info("=" * 70)

    def _get_class_name(self, collection_name: str) -> str:
        """Convert collection name to valid Weaviate class name.

        Weaviate class names must start with an uppercase letter and contain
        only alphanumeric characters (no underscores, hyphens, or dots).
        We split on non-alphanumeric chars and join as PascalCase.

        Args:
            collection_name: Collection name (e.g., "recursive_1024_100__e5-large-v2")

        Returns:
            PascalCase class name (e.g., "Recursive1024100E5LargeV2")
        """
        import re
        parts = re.split(r'[^a-zA-Z0-9]+', collection_name)
        return ''.join(part.capitalize() for part in parts if part)

    def _generate_id(self, chunk: Dict[str, Any], index: int) -> str:
        """Generate unique UUID for chunk.

        Uses UUID5 (deterministic, namespace-based) with source + chunk_id.
        This matches the Qdrant implementation exactly for consistency.

        Args:
            chunk: Chunk dictionary with metadata
            index: DEPRECATED - Kept for backwards compatibility but not used

        Returns:
            UUID string (stable across runs for same chunk)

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

        # UUID5: deterministic UUID from namespace + name
        # Uses DNS namespace (standard)
        namespace = uuid.UUID('6ba7b810-9dad-11d1-80b4-00c04fd430c8')
        unique_name = f"{source}::{chunk_id}"

        return str(uuid.uuid5(namespace, unique_name))

    def _create_schema(self) -> None:
        """Create Weaviate schema (class) for document storage.

        Creates a class with all required properties for document chunks.
        Uses external vectorization (we provide vectors).
        """
        logger.info(f"Creating Weaviate class '{self.class_name}'...")

        # Define all properties based on schema design
        properties = [
            # Content fields
            Property(
                name="content", data_type=DataType.TEXT,
                description="Chunk text content",
            ),
            Property(
                name="chunkId", data_type=DataType.TEXT,
                description="Unique chunk identifier",
            ),

            # Source tracking
            Property(
                name="source", data_type=DataType.TEXT,
                description="Source document path",
            ),
            Property(
                name="docType", data_type=DataType.TEXT,
                description="Document type (pdf/html)",
            ),
            Property(
                name="indexedAt", data_type=DataType.TEXT,
                description="ISO timestamp when indexed",
            ),

            # Certification metadata
            Property(
                name="certAll", data_type=DataType.BOOL,
                description="Applies to all certifications",
            ),
            Property(
                name="certifications",
                data_type=DataType.TEXT_ARRAY,
                description="List of certification codes",
            ),

            # Additional metadata
            Property(
                name="category", data_type=DataType.TEXT,
                description="Resource category",
            ),
            Property(
                name="examCode", data_type=DataType.TEXT,
                description="Exam code",
            ),
            Property(
                name="service", data_type=DataType.TEXT,
                description="Service name",
            ),
            Property(
                name="provider", data_type=DataType.TEXT,
                description="Cloud provider",
            ),
            Property(
                name="sourceUrl", data_type=DataType.TEXT,
                description="Original download URL",
            ),
            Property(
                name="priority", data_type=DataType.TEXT,
                description="Download priority (high/medium/low)",
            ),
            Property(
                name="name", data_type=DataType.TEXT,
                description="Human-readable document name",
            ),
            Property(
                name="characters", data_type=DataType.INT,
                description="Total character count",
            ),
            Property(
                name="pages", data_type=DataType.INT,
                description="Number of pages (PDF only)",
            ),
            Property(
                name="note", data_type=DataType.TEXT,
                description="Optional notes",
            ),
            Property(
                name="pageBoundaries", data_type=DataType.TEXT,
                description="JSON-serialized page boundaries",
            ),
            Property(
                name="extractionMethod",
                data_type=DataType.TEXT,
                description="Extraction tool used",
            ),
        ]

        # Create collection with schema
        self.client.collections.create(
            name=self.class_name,
            description="Document chunks for retrieval",
            vectorizer_config=Configure.Vectorizer.none(),  # External vectorization
            vector_index_config=Configure.VectorIndex.hnsw(
                distance_metric=VectorDistances.COSINE,
                ef_construction=self.hnsw_ef_construction,
                max_connections=self.hnsw_m,
            ),
            properties=properties
        )

        logger.info(f"Created class '{self.class_name}' with {len(properties)} properties")
        logger.info(
            "Vector config: external vectorization (none), "
            "cosine distance, HNSW index"
        )

    def _snake_to_camel(self, field_name: str) -> str:
        """Convert snake_case field name to camelCase.

        Args:
            field_name: Snake case field name (e.g., "chunk_id")

        Returns:
            Camel case field name (e.g., "chunkId")

        Examples:
            >>> self._snake_to_camel("chunk_id")
            'chunkId'
            >>> self._snake_to_camel("indexed_at")
            'indexedAt'
            >>> self._snake_to_camel("cert_all")
            'certAll'
        """
        # Handle special mappings
        field_map = {
            'chunk_id': 'chunkId',
            'doc_type': 'docType',
            'indexed_at': 'indexedAt',
            'cert_all': 'certAll',
            'exam_code': 'examCode',
            'source_url': 'sourceUrl',
            'page_boundaries': 'pageBoundaries',
            'extraction_method': 'extractionMethod',
        }

        if field_name in field_map:
            return field_map[field_name]

        # General case: convert snake_case to camelCase
        parts = field_name.split('_')
        return parts[0] + ''.join(word.capitalize() for word in parts[1:])

    def _convert_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Convert metadata from Python format to Weaviate format.

        Performs three conversions:
        1. Field names: snake_case -> camelCase
        2. Certification flags: cert_* booleans -> certifications array
        3. Timestamp: Unix float -> ISO string

        Args:
            metadata: Original metadata dictionary with snake_case fields

        Returns:
            Converted metadata dictionary with camelCase fields

        Example:
            >>> metadata = {
            ...     'chunk_id': 'chunk_001',
            ...     'cert_all': False,
            ...     'cert_SAA-C03': True,
            ...     'cert_MLA-C01': True,
            ...     'indexed_at': 1609459200.0
            ... }
            >>> converted = self._convert_metadata(metadata)
            >>> converted
            {
                'chunkId': 'chunk_001',
                'certAll': False,
                'certifications': ['SAA-C03', 'MLA-C01'],
                'indexedAt': '2021-01-01T00:00:00'
            }
        """
        converted = {}

        # Step 1: Collect certification codes from cert_* boolean flags
        cert_all = metadata.get('cert_all', False)
        cert_codes = []

        for key, value in metadata.items():
            if key.startswith('cert_') and key != 'cert_all' and value:
                # Extract code: cert_SAA-C03 -> SAA-C03
                cert_codes.append(key[5:])

        # Add certification metadata
        converted['certAll'] = cert_all
        converted['certifications'] = ['all'] if cert_all else cert_codes

        # Step 2: Convert remaining fields (skip cert_* fields)
        # Define fields that should remain as numbers (INT type in schema)
        int_fields = {'characters', 'pages'}

        for key, value in metadata.items():
            if key.startswith('cert_') or key == 'certifications':
                # Skip certification flags and certifications list (already handled)
                continue

            # Convert field name to camelCase
            camel_key = self._snake_to_camel(key)

            # Type conversion based on schema
            if key == 'indexed_at' and isinstance(value, (int, float)):
                # Convert Unix timestamp to ISO string
                converted[camel_key] = datetime.fromtimestamp(value).isoformat()
            elif key in int_fields:
                # Keep as int for INT schema fields
                converted[camel_key] = int(value) if value is not None else None
            else:
                # Convert all other fields to strings for TEXT schema fields
                # This ensures numeric metadata like chunk_id, total_chunks, page_number
                # are properly converted to strings
                converted[camel_key] = str(value) if value is not None else None

        return converted

    def _translate_filter(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        """Translate ChromaDB filter format to Weaviate GraphQL format.

        ChromaDB uses MongoDB-style operators ($or, $and) while Weaviate uses
        GraphQL-style nested dictionaries.

        Args:
            filters: ChromaDB-style filter dictionary

        Returns:
            Weaviate GraphQL filter dictionary

        Examples:
            ChromaDB: {'$or': [{'cert_all': True}, {'cert_SAA-C03': True}]}
            Weaviate: {
                "operator": "Or",
                "operands": [
                    {"path": ["certAll"], "operator": "Equal", "valueBoolean": True},
                    {"path": ["certifications"], "operator": "ContainsAny",
                     "valueText": ["SAA-C03"]}
                ]
            }

            ChromaDB: {'source': 'exam-guide.pdf'}
            Weaviate: {"path": ["source"], "operator": "Equal", "valueText": "exam-guide.pdf"}
        """
        # Handle $or operator
        if '$or' in filters:
            operands = []
            for condition in filters['$or']:
                # Each condition is a key-value pair
                for key, value in condition.items():
                    operands.append(self._build_condition(key, value))

            return {"operator": "Or", "operands": operands}

        # Handle $and operator
        elif '$and' in filters:
            operands = []
            for condition in filters['$and']:
                for key, value in condition.items():
                    operands.append(self._build_condition(key, value))

            return {"operator": "And", "operands": operands}

        # Handle simple key-value pairs (implicit AND)
        else:
            if len(filters) == 1:
                # Single condition
                key, value = list(filters.items())[0]
                return self._build_condition(key, value)
            else:
                # Multiple conditions -> AND
                operands = []
                for key, value in filters.items():
                    operands.append(self._build_condition(key, value))

                return {"operator": "And", "operands": operands}

    def _build_condition(self, key: str, value: Any) -> Dict[str, Any]:
        """Build a single Weaviate filter condition.

        Special handling for certification filters:
        - cert_all -> certAll (boolean)
        - cert_SAA-C03 -> certifications contains "SAA-C03" (array)

        Args:
            key: Field name (snake_case from ChromaDB)
            value: Field value

        Returns:
            Weaviate condition dictionary
        """
        # Special case: certification filters
        if key == 'cert_all':
            return {
                "path": ["certAll"],
                "operator": "Equal",
                "valueBoolean": value
            }
        elif key.startswith('cert_'):
            # Extract certification code: cert_SAA-C03 -> SAA-C03
            cert_code = key[5:]
            return {
                "path": ["certifications"],
                "operator": "ContainsAny",
                "valueText": [cert_code]
            }

        # Regular fields: convert field name to camelCase
        camel_key = self._snake_to_camel(key)

        # Determine value type and build condition
        if isinstance(value, bool):
            return {
                "path": [camel_key],
                "operator": "Equal",
                "valueBoolean": value
            }
        elif isinstance(value, int):
            return {
                "path": [camel_key],
                "operator": "Equal",
                "valueInt": value
            }
        else:
            # String or other
            return {
                "path": [camel_key],
                "operator": "Equal",
                "valueText": str(value)
            }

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
            batch_size: Number of chunks per batch (default: 50)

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

        logger.info(f"Adding {len(chunks)} chunks to collection '{self.class_name}'")

        # Process in batches to avoid memory issues with large datasets
        total_added = 0
        num_batches = (len(chunks) + batch_size - 1) // batch_size

        for i in range(0, len(chunks), batch_size):
            batch_num = i // batch_size + 1
            batch_chunks = chunks[i:i + batch_size]
            batch_embeddings = embeddings[i:i + batch_size]

            logger.info(f"  Adding batch {batch_num}/{num_batches} ({len(batch_chunks)} chunks)")

            # Use dynamic batch for automatic optimization
            with self.collection.batch.dynamic() as batch:
                for j, (chunk, embedding) in enumerate(zip(batch_chunks, batch_embeddings)):
                    # Generate stable UUID
                    chunk_uuid = self._generate_id(chunk, i + j)

                    # Convert metadata
                    metadata = chunk.get('metadata', {})
                    properties = self._convert_metadata(metadata)

                    # Add content to properties
                    properties['content'] = chunk['content']

                    # Add object with vector
                    batch.add_object(
                        properties=properties,
                        vector=embedding.tolist(),
                        uuid=chunk_uuid
                    )

            total_added += len(batch_chunks)

        logger.info(f"Successfully added {total_added} chunks to '{self.class_name}'")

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
                - metadata: Chunk metadata (converted back to snake_case)
                - distance: Similarity distance (cosine, 0-2)
                - id: Chunk UUID
        """
        logger.info(f"Querying with embedding (k={k})")

        # Translate filters from ChromaDB format to Weaviate format
        weaviate_filter = None
        if filters:
            weaviate_filter = self._translate_filter(filters)
            logger.debug(f"Translated filter: {weaviate_filter}")

        # Execute near_vector search using Weaviate v4 Python client
        # Pass parameters directly to near_vector (not as query builder)
        response = self.collection.query.near_vector(
            near_vector=query_embedding.tolist(),
            limit=k,
            return_metadata=MetadataQuery(distance=True)
        )

        # Format results to match VectorStore interface
        results = []
        for obj in response.objects:
            # Extract properties (camelCase from Weaviate)
            properties = obj.properties

            # Convert back to snake_case for consistency with ChromaDB/Qdrant
            metadata = self._convert_from_weaviate(properties)

            # Build result dictionary
            result = {
                'content': properties.get('content', ''),
                'metadata': metadata,
                'distance': obj.metadata.distance if obj.metadata.distance is not None else 0.0,
                'id': str(obj.uuid)
            }
            results.append(result)

        logger.info(f"Retrieved {len(results)} results")
        return results

    def _convert_from_weaviate(self, properties: Dict[str, Any]) -> Dict[str, Any]:
        """Convert Weaviate properties back to Python metadata format.

        Reverses the conversion done by _convert_metadata:
        1. Field names: camelCase -> snake_case
        2. Certification array -> cert_* boolean flags
        3. Timestamp: ISO string -> Unix float (if needed)

        Args:
            properties: Weaviate properties dictionary (camelCase)

        Returns:
            Python metadata dictionary (snake_case)
        """
        metadata = {}

        # Reverse field name mapping
        reverse_map = {
            'chunkId': 'chunk_id',
            'docType': 'doc_type',
            'indexedAt': 'indexed_at',
            'certAll': 'cert_all',
            'examCode': 'exam_code',
            'sourceUrl': 'source_url',
            'pageBoundaries': 'page_boundaries',
            'extractionMethod': 'extraction_method',
        }

        # Step 1: Handle certification metadata
        cert_all = properties.get('certAll', False)
        certifications = properties.get('certifications', [])

        metadata['cert_all'] = cert_all

        # Convert certifications array back to boolean flags
        # Note: We don't know all possible certifications, so we just set the ones we have
        for cert_code in certifications:
            if cert_code != 'all':
                metadata[f'cert_{cert_code}'] = True

        # Step 2: Convert other fields
        for key, value in properties.items():
            # Skip fields we've already handled
            if key in ('content', 'certAll', 'certifications'):
                continue

            # Convert field name to snake_case
            if key in reverse_map:
                snake_key = reverse_map[key]
            else:
                # General case: camelCase -> snake_case
                snake_key = self._camel_to_snake(key)

            metadata[snake_key] = value

        return metadata

    def _camel_to_snake(self, field_name: str) -> str:
        """Convert camelCase field name to snake_case.

        Args:
            field_name: Camel case field name (e.g., "chunkId")

        Returns:
            Snake case field name (e.g., "chunk_id")
        """
        import re
        # Insert underscore before uppercase letters and convert to lowercase
        snake = re.sub(r'(?<!^)(?=[A-Z])', '_', field_name).lower()
        return snake

    def delete_by_source(self, source_path: str) -> int:
        """Delete all chunks from a specific source document.

        Args:
            source_path: Path to source document (matches metadata['source'])

        Returns:
            Number of chunks deleted
        """
        logger.info(f"Deleting chunks from source: {source_path}")

        # Build filter for source
        weaviate_filter = {
            "path": ["source"],
            "operator": "Equal",
            "valueText": source_path
        }

        # Delete objects matching filter
        try:
            result = self.collection.data.delete_many(
                where=weaviate_filter
            )

            deleted_count = result.successful if hasattr(result, 'successful') else 0
            logger.info(f"Deleted {deleted_count} chunks from '{source_path}'")
            return deleted_count

        except Exception as e:
            logger.error(f"Error deleting chunks: {e}")
            return 0

    def reset(self) -> None:
        """Clear all data from the vector store.

        WARNING: This operation cannot be undone.
        Deletes and recreates the collection.
        """
        logger.warning(f"Resetting collection '{self.class_name}' - all data will be lost!")

        try:
            # Delete the collection
            self.client.collections.delete(self.class_name)
            logger.info(f"Deleted collection '{self.class_name}'")

            # Recreate the collection with same schema
            self._create_schema()
            logger.info(f"Recreated collection '{self.class_name}'")

            # Re-get collection reference
            self.collection = self.client.collections.get(self.class_name)

        except Exception as e:
            logger.error(f"Error resetting collection: {e}")
            raise

    def count(self) -> int:
        """Get the total number of chunks in the vector store.

        Returns:
            Total count of stored chunks
        """
        try:
            # Weaviate doesn't have a direct count() method
            # We need to aggregate or fetch with limit
            agg = self.collection.aggregate.over_all(total_count=True)

            if hasattr(agg, 'total_count') and agg.total_count is not None:
                return agg.total_count
            else:
                # Fallback: try to get from properties
                return 0

        except Exception as e:
            logger.warning(f"Could not get count: {e}")
            return 0

    def get_all_metadata(self) -> List[Dict[str, Any]]:
        """Get metadata for all chunks in the vector store.

        Returns:
            List of metadata dictionaries, one per chunk

        Note:
            This fetches ALL objects, which may be slow for large collections.
            Used for change detection and building in-memory index.
        """
        logger.info(f"Fetching all metadata from '{self.class_name}'")

        all_metadata = []

        try:
            # Fetch all objects in batches
            # Weaviate requires pagination for large datasets
            offset = 0
            limit = 1000  # Fetch 1000 at a time

            while True:
                # Query without vector search (just fetch objects)
                response = self.collection.query.fetch_objects(
                    limit=limit,
                    offset=offset
                )

                if not response.objects:
                    break

                for obj in response.objects:
                    # Convert properties to metadata
                    metadata = self._convert_from_weaviate(obj.properties)
                    all_metadata.append(metadata)

                # Move to next batch
                offset += limit

                # Stop if we got fewer results than limit (last batch)
                if len(response.objects) < limit:
                    break

            logger.info(f"Retrieved metadata for {len(all_metadata)} chunks")
            return all_metadata

        except Exception as e:
            logger.error(f"Error fetching metadata: {e}")
            return []

    def close(self) -> None:
        """Close Weaviate client connection."""
        if hasattr(self, 'client'):
            self.client.close()
            logger.info("Weaviate client connection closed")
