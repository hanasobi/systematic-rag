#!/usr/bin/env python3
"""Indexing pipeline step: Load chunks + embeddings, index into vector database.

Decoupled pipeline step 3/4. Reads JSONL chunk files and their matching
.npz embedding files, indexes everything into a vector database (ChromaDB,
Qdrant, or Weaviate). Supports both embedded mode (local development) and
server mode (production/EKS).

Usage:
    # Embedded mode (ChromaDB, default):
    python scripts/pipeline/run_indexing.py \
        --chunks data/processed/chunks/recursive_512_50 \
        --embeddings data/processed/embeddings/recursive_512_50/bge-large-en-v1.5 \
        --chunking-config recursive_512_50 \
        --model-name bge-large-en-v1.5

    # Server mode (Qdrant with HNSW tuning):
    python scripts/pipeline/run_indexing.py \
        --chunks data/processed/chunks/recursive_1024_100 \
        --embeddings data/processed/embeddings/recursive_1024_100/e5-large-v2 \
        --chunking-config recursive_1024_100 \
        --model-name e5-large-v2 \
        --vectordb-type qdrant \
        --vectordb-host qdrant.ml-models.svc.cluster.local \
        --vectordb-port 6333 \
        --hnsw-ef-construction 128 --hnsw-m 16
"""

import argparse
import json
import logging
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from rag_experiments.vectorstores.factory import (  # noqa: E402
    create_vectorstore,
    SUPPORTED_DB_TYPES,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "indexes"


def collection_name_from_config(
    chunking_config: str, model_name: str, search_mode: str = "dense"
) -> str:
    """Build collection name from config.

    Example (dense): recursive_512_50, bge-large-en-v1.5
          -> recursive_512_50__bge-large-en-v1.5

    Example (hybrid): recursive_512_50, bge-large-en-v1.5
          -> recursive_512_50__bge-large-en-v1.5__hybrid
    """
    name = f"{chunking_config}__{model_name}"
    if search_mode == "hybrid":
        name += "__hybrid"
    return name


def match_chunks_and_embeddings(
    chunks_dir: Path,
    embeddings_dir: Path,
) -> List[Tuple[str, Path, Path]]:
    """Match JSONL chunk files with their corresponding .npz embedding files.

    Returns list of (doc_name, jsonl_path, npz_path) tuples for matched files.
    Unmatched files are logged as warnings.
    """
    # Build lookup of available embeddings
    npz_files = {p.stem: p for p in embeddings_dir.glob("*.npz")}

    pairs = []
    unmatched = []

    for jsonl_path in sorted(chunks_dir.glob("*.jsonl")):
        doc_name = jsonl_path.stem  # e.g., shared__service-docs__s3__faq.html
        if doc_name in npz_files:
            pairs.append((doc_name, jsonl_path, npz_files[doc_name]))
        else:
            unmatched.append(doc_name)

    if unmatched:
        logger.warning(
            f"{len(unmatched)} JSONL files have no matching .npz: "
            f"{unmatched[:5]}{'...' if len(unmatched) > 5 else ''}"
        )

    return pairs


def load_and_merge(
    pairs: List[Tuple[str, Path, Path]],
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Load all chunks and embeddings, merge into aligned lists.

    Returns:
        Tuple of (all_chunks, all_embeddings) where chunks[i] corresponds
        to embeddings[i].

    Raises:
        ValueError: If chunk count doesn't match embedding count for a document.
    """
    all_chunks: List[Dict[str, Any]] = []
    all_embeddings_list: List[np.ndarray] = []

    for doc_name, jsonl_path, npz_path in pairs:
        # Load chunks
        chunks = []
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    chunks.append(json.loads(line))

        # Load embeddings
        data = np.load(npz_path)
        embeddings = data["embeddings"]

        # Validate alignment
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk/embedding count mismatch for {doc_name}: "
                f"{len(chunks)} chunks vs {len(embeddings)} embeddings"
            )

        all_chunks.extend(chunks)
        all_embeddings_list.append(embeddings)

    if not all_embeddings_list:
        return [], np.array([]).reshape(0, 0)

    all_embeddings = np.vstack(all_embeddings_list)
    return all_chunks, all_embeddings


def run_indexing_config(
    chunks_dir: Path,
    embeddings_dir: Path,
    output_dir: Path,
    chunking_config: str,
    model_name: str,
    snapshot: bool = False,
    force: bool = False,
    batch_size: int = 500,
    vectordb_type: str = "chromadb",
    vectordb_host: Optional[str] = None,
    vectordb_port: Optional[int] = None,
    hnsw_ef_construction: Optional[int] = None,
    hnsw_m: Optional[int] = None,
    search_mode: str = "dense",
) -> Dict[str, Any]:
    """Run indexing for a single chunking+embedding configuration.

    Args:
        chunks_dir: Directory with JSONL chunk files
        embeddings_dir: Directory with .npz embedding files
        output_dir: Base output directory for indexes
        chunking_config: Chunking config name (e.g., recursive_512_50)
        model_name: Embedding model dir name (e.g., bge-large-en-v1.5)
        snapshot: Create .tar.gz snapshot (embedded mode only)
        force: Overwrite existing index
        batch_size: Insertion batch size for progress logging
        vectordb_type: Vector database type (chromadb, qdrant, weaviate)
        vectordb_host: Server hostname (server mode)
        vectordb_port: Server port (server mode)
        hnsw_ef_construction: HNSW ef_construction (Qdrant/Weaviate)
        hnsw_m: HNSW M parameter (Qdrant/Weaviate)
        search_mode: "dense" (default) or "hybrid" (indexes both dense + BM25 sparse)

    Returns:
        Manifest dict with statistics
    """
    coll_name = collection_name_from_config(chunking_config, model_name, search_mode)
    index_dir = output_dir / coll_name
    server_mode = vectordb_host is not None

    # Check if already exists (embedded mode only — server mode always indexes)
    manifest_path = index_dir / "manifest.json"
    if not server_mode and manifest_path.exists() and not force:
        logger.info(
            f"Skipping {coll_name} (exists, use --force to overwrite)"
        )
        with open(manifest_path) as f:
            return json.load(f)

    index_dir.mkdir(parents=True, exist_ok=True)

    # Match and load data
    logger.info(f"Matching chunks and embeddings for {coll_name} ...")
    pairs = match_chunks_and_embeddings(chunks_dir, embeddings_dir)

    if not pairs:
        logger.warning("No matched chunk/embedding pairs found")
        return {
            "collection_name": coll_name,
            "documents_processed": 0,
            "total_chunks_indexed": 0,
        }

    logger.info(f"Loading {len(pairs)} documents ...")
    all_chunks, all_embeddings = load_and_merge(pairs)
    embedding_dim = int(all_embeddings.shape[1])

    enable_sparse = search_mode == "hybrid"

    logger.info(
        f"Indexing {len(all_chunks)} chunks "
        f"(dim={embedding_dim}, mode={search_mode}) into {vectordb_type} ..."
    )

    # Build BM25 sparse vectors if hybrid mode
    sparse_vecs = None
    if enable_sparse:
        from rag_experiments.sparse.bm25 import BM25SparseEncoder
        from qdrant_client.models import SparseVector as QdrantSparseVector

        logger.info("Building BM25 vocabulary from corpus ...")
        bm25_encoder = BM25SparseEncoder()
        all_texts = [c["content"] for c in all_chunks]
        bm25_encoder.fit(all_texts)

        logger.info("Encoding sparse vectors ...")
        bm25_svs = bm25_encoder.encode_documents(all_texts)

        # Convert our SparseVector to Qdrant SparseVector
        sparse_vecs = [
            QdrantSparseVector(indices=sv.indices, values=sv.values)
            for sv in bm25_svs
        ]

        # Save BM25 vocabulary for later use in eval
        vocab_path = index_dir / "bm25_vocab.json"
        bm25_encoder.save(str(vocab_path))
        logger.info(f"BM25 vocabulary saved: {vocab_path}")

    # Create VectorStore (embedded or server mode)
    db_path = str(index_dir / f"{vectordb_type}_db") if not server_mode else None
    store = create_vectorstore(
        db_type=vectordb_type,
        collection=coll_name,
        embedding_dim=embedding_dim,
        path=db_path,
        host=vectordb_host,
        port=vectordb_port,
        hnsw_ef_construction=hnsw_ef_construction,
        hnsw_m=hnsw_m,
        enable_sparse=enable_sparse,
    )

    # Force: reset existing collection
    if force:
        try:
            store.reset()
            logger.info(f"Force mode: reset collection '{coll_name}'")
        except Exception:
            pass  # Collection may not exist yet

    start_time = time.time()

    # Insert in batches (for progress logging)
    total_indexed = 0
    num_batches = (len(all_chunks) + batch_size - 1) // batch_size

    for i in range(0, len(all_chunks), batch_size):
        batch_num = i // batch_size + 1
        batch_chunks = all_chunks[i:i + batch_size]
        batch_embeddings = all_embeddings[i:i + batch_size]
        batch_sparse = sparse_vecs[i:i + batch_size] if sparse_vecs else None

        if batch_sparse is not None:
            store.add(batch_chunks, batch_embeddings, sparse_vectors=batch_sparse)
        else:
            store.add(batch_chunks, batch_embeddings)
        total_indexed += len(batch_chunks)

        if batch_num % 10 == 0 or batch_num == num_batches:
            logger.info(
                f"  Batch {batch_num}/{num_batches}: "
                f"{total_indexed}/{len(all_chunks)} chunks indexed"
            )

    elapsed = time.time() - start_time

    logger.info(
        f"Indexed {total_indexed} chunks in {elapsed:.1f}s "
        f"({total_indexed / max(elapsed, 0.001):.0f} chunks/s)"
    )

    # Verify
    final_count = store.count()
    logger.info(f"{vectordb_type} collection '{coll_name}': {final_count} documents")

    # Create snapshot (embedded mode only)
    if snapshot and not server_mode:
        snapshot_dir = index_dir / f"{vectordb_type}_db"
        tar_path = index_dir / f"{vectordb_type}_db.tar.gz"
        logger.info(f"Creating snapshot: {tar_path}")
        with tarfile.open(tar_path, "w:gz") as tar:
            tar.add(snapshot_dir, arcname=f"{vectordb_type}_db")
        tar_size_mb = tar_path.stat().st_size / (1024 * 1024)
        logger.info(f"Snapshot size: {tar_size_mb:.1f} MB")

    # Build HNSW info for manifest
    hnsw_params: Optional[Dict[str, Any]] = None
    if hnsw_ef_construction is not None or hnsw_m is not None:
        hnsw_params = {}
        if hnsw_ef_construction is not None:
            hnsw_params["ef_construction"] = hnsw_ef_construction
        if hnsw_m is not None:
            hnsw_params["m"] = hnsw_m

    # Write manifest
    manifest: Dict[str, Any] = {
        "collection_name": coll_name,
        "chunking_config": chunking_config,
        "model_name": model_name,
        "vectordb_type": vectordb_type,
        "search_mode": search_mode,
        "server_mode": server_mode,
        "embedding_dimension": embedding_dim,
        "documents_processed": len(pairs),
        "total_chunks_indexed": total_indexed,
        "verified_count": final_count,
        "batch_size": batch_size,
        "elapsed_seconds": round(elapsed, 1),
        "chunks_per_second": round(
            total_indexed / max(elapsed, 0.001), 1
        ),
        "snapshot": snapshot and not server_mode,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    if hnsw_params:
        manifest["hnsw_params"] = hnsw_params

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def main():
    parser = argparse.ArgumentParser(
        description="Run indexing pipeline step"
    )

    parser.add_argument(
        "--chunks", type=Path, required=True,
        help="Chunking config directory with JSONL files"
    )
    parser.add_argument(
        "--embeddings", type=Path, required=True,
        help="Embedding directory with .npz files"
    )
    parser.add_argument(
        "--chunking-config", type=str, required=True,
        help="Chunking config name (e.g., recursive_512_50)"
    )
    parser.add_argument(
        "--model-name", type=str, required=True,
        help="Embedding model dir name (e.g., bge-large-en-v1.5)"
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help=f"Output directory (default: {DEFAULT_OUTPUT})"
    )
    parser.add_argument(
        "--snapshot", action="store_true",
        help="Create .tar.gz snapshot (embedded mode only)"
    )
    parser.add_argument(
        "--batch-size", type=int, default=500,
        help="Insertion batch size (default: 500)"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite existing index"
    )

    # Vector database options
    parser.add_argument(
        "--vectordb-type", type=str, default="chromadb",
        choices=list(SUPPORTED_DB_TYPES),
        help="Vector database type (default: chromadb)"
    )
    parser.add_argument(
        "--vectordb-host", type=str, default=None,
        help="Vector database server hostname (server mode)"
    )
    parser.add_argument(
        "--vectordb-port", type=int, default=None,
        help="Vector database server port (server mode)"
    )
    parser.add_argument(
        "--hnsw-ef-construction", type=int, default=None,
        help="HNSW ef_construction parameter (Qdrant/Weaviate)"
    )
    parser.add_argument(
        "--hnsw-m", type=int, default=None,
        help="HNSW M parameter (Qdrant/Weaviate)"
    )
    parser.add_argument(
        "--search-mode", type=str, default="dense",
        choices=["dense", "hybrid"],
        help="Search mode: dense (default) or hybrid (dense + BM25 sparse)"
    )

    args = parser.parse_args()

    chunks_dir = args.chunks
    if not chunks_dir.is_absolute():
        chunks_dir = PROJECT_ROOT / chunks_dir

    embeddings_dir = args.embeddings
    if not embeddings_dir.is_absolute():
        embeddings_dir = PROJECT_ROOT / embeddings_dir

    logger.info(f"Chunks: {chunks_dir}")
    logger.info(f"Embeddings: {embeddings_dir}")
    logger.info(f"Output: {args.output}")
    logger.info(f"VectorDB: {args.vectordb_type}")
    logger.info(f"Search mode: {args.search_mode}")
    if args.vectordb_host:
        logger.info(f"Server: {args.vectordb_host}:{args.vectordb_port}")

    result = run_indexing_config(
        chunks_dir=chunks_dir,
        embeddings_dir=embeddings_dir,
        output_dir=args.output,
        chunking_config=args.chunking_config,
        model_name=args.model_name,
        snapshot=args.snapshot,
        batch_size=args.batch_size,
        force=args.force,
        vectordb_type=args.vectordb_type,
        vectordb_host=args.vectordb_host,
        vectordb_port=args.vectordb_port,
        hnsw_ef_construction=args.hnsw_ef_construction,
        hnsw_m=args.hnsw_m,
        search_mode=args.search_mode,
    )

    # Print summary
    print(f"\n{'='*50}")
    print(f"Collection: {result['collection_name']}")
    print(f"VectorDB:   {result.get('vectordb_type', 'chromadb')}")
    print(f"Documents:  {result['documents_processed']}")
    print(f"Chunks:     {result['total_chunks_indexed']}")
    print(
        f"Rate:       "
        f"{result.get('chunks_per_second', 0):.0f} chunks/s"
    )
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
