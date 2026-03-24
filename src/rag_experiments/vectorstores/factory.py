"""VectorStore factory for creating database backends by type.

Centralizes VectorStore instantiation for pipeline scripts.
Supports ChromaDB, Qdrant, and Weaviate with both embedded and server modes.
"""

import logging
from typing import Any, Dict, Optional

from ..base import VectorStore

logger = logging.getLogger(__name__)

SUPPORTED_DB_TYPES = ("chromadb", "qdrant", "weaviate")


def create_vectorstore(
    db_type: str,
    collection: str,
    embedding_dim: int = 1024,
    path: Optional[str] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    hnsw_ef_construction: Optional[int] = None,
    hnsw_m: Optional[int] = None,
    enable_sparse: bool = False,
) -> VectorStore:
    """Create a VectorStore instance by database type.

    Args:
        db_type: Database type ("chromadb", "qdrant", "weaviate")
        collection: Collection/class name
        embedding_dim: Embedding vector dimension
        path: Local storage path (embedded mode, ChromaDB/Qdrant only)
        host: Server hostname (server mode)
        port: Server port (server mode)
        hnsw_ef_construction: HNSW ef_construction parameter (Qdrant/Weaviate)
        hnsw_m: HNSW M parameter (Qdrant/Weaviate)
        enable_sparse: Enable sparse vectors for hybrid search (Qdrant only)

    Returns:
        VectorStore instance

    Raises:
        ValueError: If db_type is unsupported, or enable_sparse used with non-Qdrant
    """
    if db_type not in SUPPORTED_DB_TYPES:
        raise ValueError(
            f"Unsupported db_type '{db_type}'. "
            f"Supported: {', '.join(SUPPORTED_DB_TYPES)}"
        )

    if enable_sparse and db_type != "qdrant":
        raise ValueError(
            f"enable_sparse is only supported for Qdrant, not '{db_type}'."
        )

    if db_type == "chromadb":
        from .chroma_vectorstore import ChromaVectorStore

        kwargs: Dict[str, Any] = {"collection": collection}
        if host:
            kwargs["host"] = host
            kwargs["port"] = port or 8000
        elif path:
            kwargs["path"] = path
        return ChromaVectorStore(**kwargs)

    elif db_type == "qdrant":
        from .qdrant_vectorstore import QdrantVectorStore

        kwargs_q: Dict[str, Any] = {
            "collection": collection,
            "embedding_dim": embedding_dim,
        }
        if host:
            kwargs_q["host"] = host
            kwargs_q["port"] = port or 6333
        elif path:
            kwargs_q["path"] = path
        if hnsw_ef_construction is not None:
            kwargs_q["hnsw_ef_construction"] = hnsw_ef_construction
        if hnsw_m is not None:
            kwargs_q["hnsw_m"] = hnsw_m
        if enable_sparse:
            kwargs_q["enable_sparse"] = True
        return QdrantVectorStore(**kwargs_q)

    else:  # weaviate
        from .weaviate_vectorstore import WeaviateVectorStore

        if not host:
            raise ValueError(
                "Weaviate requires server mode (host must be provided)."
            )
        kwargs_w: Dict[str, Any] = {
            "host": host,
            "port": port or 8080,
            "collection": collection,
            "embedding_dim": embedding_dim,
        }
        if hnsw_ef_construction is not None:
            kwargs_w["hnsw_ef_construction"] = hnsw_ef_construction
        if hnsw_m is not None:
            kwargs_w["hnsw_m"] = hnsw_m
        return WeaviateVectorStore(**kwargs_w)
