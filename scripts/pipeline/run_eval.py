#!/usr/bin/env python3
"""Retrieval evaluation pipeline step: Query vector index, compute metrics.

Decoupled pipeline step 4/4. Opens a vector database index, embeds eval
queries with the same model used for indexing, queries the index, and
computes retrieval metrics (precision@k, recall@k, MRR, nDCG).

Supports three search modes:
- dense: Standard dense embedding search (default)
- bm25: Pure BM25 sparse keyword search
- hybrid: Alpha-weighted fusion of dense + sparse results

Usage:
    # Dense mode (default, backward compatible):
    python scripts/pipeline/run_eval.py \
        --index data/processed/indexes/recursive_1024_100__e5-large-v2 \
        --model intfloat/e5-large-v2 --model-type e5 \
        --vectordb-type qdrant --vectordb-host qdrant.ml-models.svc.cluster.local \
        --k 5 10 20

    # BM25 mode:
    python scripts/pipeline/run_eval.py \
        --index data/processed/indexes/recursive_1024_100__e5-large-v2__hybrid \
        --model intfloat/e5-large-v2 --model-type e5 \
        --vectordb-type qdrant --vectordb-host qdrant.ml-models.svc.cluster.local \
        --search-mode bm25 --k 5 10 20

    # Hybrid mode (alpha=0.7 = 70% dense + 30% sparse):
    python scripts/pipeline/run_eval.py \
        --index data/processed/indexes/recursive_1024_100__e5-large-v2__hybrid \
        --model intfloat/e5-large-v2 --model-type e5 \
        --vectordb-type qdrant --vectordb-host qdrant.ml-models.svc.cluster.local \
        --search-mode hybrid --alpha 0.7 --k 5 10 20
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np

# Add paths for imports
PROJECT_ROOT_PATH = str(Path(__file__).parent.parent.parent)
sys.path.insert(0, str(Path(PROJECT_ROOT_PATH) / "src"))
sys.path.insert(0, PROJECT_ROOT_PATH)

from rag_experiments.evaluation import (  # noqa: E402
    RetrievalExpectation,
    RetrievalMetrics,
)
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
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "evaluation" / "results"
DEFAULT_DATASET = PROJECT_ROOT / "data" / "evaluation" / "aws_cert_eval_v1.json"


def load_eval_dataset(dataset_path: Path) -> List[RetrievalExpectation]:
    """Load evaluation dataset from JSON file.

    Args:
        dataset_path: Path to JSON dataset file

    Returns:
        List of RetrievalExpectation objects
    """
    with open(dataset_path) as f:
        data = json.load(f)

    queries = []
    for query_data in data.get("queries", []):
        queries.append(RetrievalExpectation.from_dict(query_data))

    logger.info(f"Loaded {len(queries)} eval queries from {dataset_path}")
    return queries


def embed_query(embedder, query: str) -> np.ndarray:
    """Embed a single query using the embedder.

    Args:
        embedder: Embedder instance with embed() method
        query: Query text

    Returns:
        Query embedding as numpy array
    """
    return embedder.embed(query, query_mode=True)


def evaluate_query(
    chunks: List[Dict[str, Any]],
    ground_truth: RetrievalExpectation,
    k: int,
) -> Dict[str, Any]:
    """Evaluate retrieval results for a single query.

    Args:
        chunks: Retrieved chunks
        ground_truth: Expected results
        k: k value used for retrieval

    Returns:
        Dict with metrics for this query
    """
    result: Dict[str, Any] = {
        "query": ground_truth.query,
        "query_type": ground_truth.query_type,
        "is_negative_test": ground_truth.is_negative_test,
    }

    if ground_truth.is_negative_test:
        result["false_positive_rate"] = (
            RetrievalMetrics.false_positive_rate(chunks, ground_truth)
        )
    else:
        # Positive test metrics with attribution
        precision_with_attr = (
            RetrievalMetrics.precision_at_k_with_attribution(
                chunks, ground_truth, k=k
            )
        )
        result[f"precision_at_{k}"] = precision_with_attr["precision"]
        result["attribution"] = precision_with_attr["attribution"]

        result[f"recall_at_{k}"] = RetrievalMetrics.recall_at_k(
            chunks, ground_truth, k=k
        )
        result["mrr"] = RetrievalMetrics.reciprocal_rank(
            chunks, ground_truth
        )
        result[f"ndcg_at_{k}"] = RetrievalMetrics.ndcg_at_k(
            chunks, ground_truth, k=k
        )
        result["source_coverage"] = RetrievalMetrics.source_coverage(
            chunks, ground_truth
        )

    return result


def compute_latency_percentiles(
    latencies_ms: List[float],
    prefix: str = "search",
) -> Dict[str, float]:
    """Compute latency percentiles from a list of latencies.

    Args:
        latencies_ms: List of latency values in milliseconds
        prefix: Key prefix (e.g. "search", "rerank", "total")

    Returns:
        Dict with p50, p95, p99, mean latency values
    """
    if not latencies_ms:
        return {
            f"{prefix}_latency_p50_ms": 0.0,
            f"{prefix}_latency_p95_ms": 0.0,
            f"{prefix}_latency_p99_ms": 0.0,
            f"{prefix}_latency_mean_ms": 0.0,
        }

    arr = np.array(latencies_ms)
    return {
        f"{prefix}_latency_p50_ms": round(float(np.percentile(arr, 50)), 2),
        f"{prefix}_latency_p95_ms": round(float(np.percentile(arr, 95)), 2),
        f"{prefix}_latency_p99_ms": round(float(np.percentile(arr, 99)), 2),
        f"{prefix}_latency_mean_ms": round(float(np.mean(arr)), 2),
    }


def _resolve_db_path(index_dir: Path, vectordb_type: str) -> Optional[str]:
    """Find the local database path inside an index directory.

    Supports both new naming ({vectordb_type}_db) and legacy (chroma_db).
    Returns None if no local DB directory exists.
    """
    # New naming convention: {vectordb_type}_db
    new_path = index_dir / f"{vectordb_type}_db"
    if new_path.exists():
        return str(new_path)

    # Legacy: chroma_db (backward compat for Phase 1+2 indexes)
    if vectordb_type == "chromadb":
        legacy_path = index_dir / "chroma_db"
        if legacy_path.exists():
            return str(legacy_path)

    return None


def _build_results_filename(
    collection_name: str,
    vectordb_type: str,
    search_mode: str,
    alpha: float,
    rerank_model: Optional[str] = None,
) -> str:
    """Build the results JSON filename including search mode and reranker info.

    Examples:
        dense:    collection__qdrant__dense_eval.json
        bm25:     collection__qdrant__bm25_eval.json
        hybrid:   collection__qdrant__hybrid_a7_eval.json
        reranked: collection__qdrant__bge-reranker-v2-m3_eval.json
    """
    if rerank_model:
        # Use short model name (last part of HuggingFace model ID)
        short_name = rerank_model.split("/")[-1]
        return f"{collection_name}__{vectordb_type}__{short_name}_eval.json"
    if search_mode == "hybrid":
        alpha_str = f"a{int(alpha * 10)}"
        return f"{collection_name}__{vectordb_type}__{search_mode}_{alpha_str}_eval.json"
    return f"{collection_name}__{vectordb_type}__{search_mode}_eval.json"


def _retrieve_dense(store, query_emb: np.ndarray, k: int) -> List[Dict[str, Any]]:
    """Dense-only retrieval."""
    return store.query(query_emb, k=k)


def _retrieve_bm25(store, bm25_encoder, query_text: str, k: int) -> List[Dict[str, Any]]:
    """BM25-only sparse retrieval."""
    from qdrant_client.models import SparseVector as QdrantSparseVector

    sv = bm25_encoder.encode_query(query_text)
    qdrant_sv = QdrantSparseVector(indices=sv.indices, values=sv.values)
    return store.query_sparse(qdrant_sv, k=k)


def _retrieve_hybrid(
    store,
    query_emb: np.ndarray,
    bm25_encoder,
    query_text: str,
    alpha: float,
    k: int,
) -> List[Dict[str, Any]]:
    """Hybrid retrieval: dense + sparse with alpha-weighted score fusion.

    Over-retrieves 2x k from each source for better fusion coverage,
    then normalizes and blends scores before returning top-k.
    """
    from qdrant_client.models import SparseVector as QdrantSparseVector
    from rag_experiments.sparse.score_fusion import fuse_results

    fetch_k = k * 2

    # Dense results
    dense_results = store.query(query_emb, k=fetch_k)
    dense_for_fusion = [
        {"chunk_id": r["id"], "score": r["distance"]} for r in dense_results
    ]

    # Sparse results
    sv = bm25_encoder.encode_query(query_text)
    qdrant_sv = QdrantSparseVector(indices=sv.indices, values=sv.values)
    sparse_results = store.query_sparse(qdrant_sv, k=fetch_k)
    sparse_for_fusion = [
        {"chunk_id": r["id"], "score": r["distance"]} for r in sparse_results
    ]

    # Alpha-weighted score fusion
    fused = fuse_results(dense_for_fusion, sparse_for_fusion, alpha=alpha, k=k)

    # Map chunk_id back to full result dicts (content, metadata)
    result_map: Dict[str, Dict[str, Any]] = {}
    for r in dense_results:
        result_map[r["id"]] = r
    for r in sparse_results:
        if r["id"] not in result_map:
            result_map[r["id"]] = r

    merged = []
    for f in fused:
        if f["chunk_id"] in result_map:
            entry = dict(result_map[f["chunk_id"]])
            entry["distance"] = f["score"]
            merged.append(entry)

    return merged


def run_eval_config(
    index_dir: Path,
    collection_name: str,
    embedder,
    dataset_path: Path,
    k_values: List[int],
    output_dir: Path = DEFAULT_OUTPUT,
    mlflow_experiment: Optional[str] = None,
    vectordb_type: str = "chromadb",
    vectordb_host: Optional[str] = None,
    vectordb_port: Optional[int] = None,
    search_mode: str = "dense",
    alpha: float = 0.5,
    bm25_vocab_path: Optional[str] = None,
    reranker=None,
    retrieve_k: Optional[int] = None,
) -> Dict[str, Any]:
    """Run retrieval evaluation for a single index configuration.

    Supports three search modes:
    - "dense": Standard dense embedding search (default, backward compatible)
    - "bm25": Pure BM25 sparse keyword search
    - "hybrid": Alpha-weighted fusion of dense + sparse results

    With optional reranking (Phase 5):
    - Over-retrieves retrieve_k candidates, reranks, takes top-k
    - Tracks search, rerank, and total latencies separately

    Args:
        index_dir: Directory containing the vector DB (embedded mode)
        collection_name: Collection name in the vector DB
        embedder: Embedder instance for query embedding (not used in bm25 mode)
        dataset_path: Path to evaluation dataset JSON
        k_values: List of k values to evaluate
        output_dir: Directory for result JSON files
        mlflow_experiment: MLflow experiment name (None to skip logging)
        vectordb_type: Vector database type (chromadb, qdrant, weaviate)
        vectordb_host: Server hostname (server mode)
        vectordb_port: Server port (server mode)
        search_mode: "dense", "bm25", or "hybrid"
        alpha: Hybrid blending weight (1.0=pure dense, 0.0=pure sparse)
        bm25_vocab_path: Path to BM25 vocabulary JSON (auto-detects from index_dir)
        reranker: Optional Reranker instance (None = no reranking)
        retrieve_k: Over-retrieval count for reranking (default: None = use k)

    Returns:
        Summary dict with aggregated metrics
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    rerank_model_name = getattr(reranker, 'model_name', None) if reranker else None

    # Backward compat: dense-only collections use legacy filename (no search_mode suffix)
    # Hybrid collections always include search_mode to distinguish dense/bm25/hybrid evals
    # Reranked runs always include the reranker model name
    if rerank_model_name:
        results_path = output_dir / _build_results_filename(
            collection_name, vectordb_type, search_mode, alpha,
            rerank_model=rerank_model_name,
        )
    elif search_mode == "dense" and not collection_name.endswith("__hybrid"):
        results_path = output_dir / f"{collection_name}__{vectordb_type}_eval.json"
    else:
        results_path = output_dir / _build_results_filename(
            collection_name, vectordb_type, search_mode, alpha
        )

    server_mode = vectordb_host is not None

    # Enable sparse/named vector support when:
    # - search mode requires it (bm25, hybrid), OR
    # - the collection is a hybrid collection (uses named vectors "dense" + "bm25")
    # Without this, querying a named-vector collection in dense mode would fail
    # because Qdrant requires `using="dense"` for named vector collections.
    is_hybrid_collection = collection_name.endswith("__hybrid")
    enable_sparse = is_hybrid_collection or search_mode in ("bm25", "hybrid")

    # Create VectorStore
    if server_mode:
        db_path = None
    else:
        db_path = _resolve_db_path(index_dir, vectordb_type)
        if db_path is None:
            raise FileNotFoundError(
                f"No {vectordb_type} database found in {index_dir}. "
                "Run indexing first or restore snapshot."
            )

    store = create_vectorstore(
        db_type=vectordb_type,
        collection=collection_name,
        path=db_path,
        host=vectordb_host,
        port=vectordb_port,
        enable_sparse=enable_sparse,
    )

    # Load BM25 encoder if needed
    bm25_encoder = None
    if search_mode in ("bm25", "hybrid"):
        from rag_experiments.sparse.bm25 import BM25SparseEncoder

        if bm25_vocab_path is None:
            bm25_vocab_path = str(index_dir / "bm25_vocab.json")
        bm25_encoder = BM25SparseEncoder.load(bm25_vocab_path)
        logger.info(f"Loaded BM25 vocabulary from {bm25_vocab_path}")

    # Load dataset
    queries = load_eval_dataset(dataset_path)

    logger.info(f"Evaluating {collection_name}")
    logger.info(f"  VectorDB: {vectordb_type} ({'server' if server_mode else 'embedded'})")
    mode_info = f"  Search mode: {search_mode}"
    if search_mode == "hybrid":
        mode_info += f" (alpha={alpha})"
    logger.info(mode_info)
    if reranker:
        logger.info(f"  Reranker: {rerank_model_name} (retrieve_k={retrieve_k})")
    logger.info(f"  Queries: {len(queries)}")
    logger.info(f"  k values: {k_values}")

    # Pre-embed all queries once (skip for pure BM25 mode)
    query_embeddings = []
    embedding_times_ms = []
    avg_embedding_ms = 0.0

    if search_mode != "bm25":
        logger.info("Embedding all queries...")
        for i, gt in enumerate(queries):
            t0 = time.perf_counter()
            emb = embed_query(embedder, gt.query)
            ms = (time.perf_counter() - t0) * 1000
            query_embeddings.append(emb)
            embedding_times_ms.append(ms)
        if len(embedding_times_ms) > 1:
            avg_embedding_ms = sum(embedding_times_ms[1:]) / len(embedding_times_ms[1:])
        elif embedding_times_ms:
            avg_embedding_ms = embedding_times_ms[0]
        logger.info(
            f"  Embedded {len(queries)} queries "
            f"(avg={avg_embedding_ms:.2f}ms, first={embedding_times_ms[0]:.2f}ms)"
        )
    else:
        query_embeddings = [None] * len(queries)
        embedding_times_ms = [0.0] * len(queries)

    # Warmup: full pass for dense/hybrid modes
    if search_mode == "dense" and query_embeddings and query_embeddings[0] is not None:
        max_k = max(k_values)
        logger.info(f"Warmup: {len(query_embeddings)} queries with k={max_k} (not measured)")
        for emb in query_embeddings:
            store.query(emb, k=max_k)

    # Run evaluation for each k
    all_metrics = {}
    all_per_query = {}

    for k in k_values:
        # Over-retrieve when reranking, otherwise use k directly
        fetch_k = retrieve_k if reranker and retrieve_k else k

        rerank_info = f", retrieve_k={fetch_k}" if reranker else ""
        logger.info(f"--- Evaluating k={k} ({search_mode}{rerank_info}) ---")
        per_query_results = []
        search_latencies = []
        rerank_latencies = []
        total_latencies = []

        for i, (gt, query_emb) in enumerate(
            zip(queries, query_embeddings), 1
        ):
            t0 = time.perf_counter()
            if search_mode == "dense":
                chunks = _retrieve_dense(store, query_emb, fetch_k)
            elif search_mode == "bm25":
                chunks = _retrieve_bm25(store, bm25_encoder, gt.query, fetch_k)
            else:  # hybrid
                chunks = _retrieve_hybrid(
                    store, query_emb, bm25_encoder, gt.query, alpha, fetch_k
                )
            search_ms = (time.perf_counter() - t0) * 1000
            search_latencies.append(search_ms)

            # Rerank if reranker is provided
            rerank_ms = 0.0
            if reranker:
                t1 = time.perf_counter()
                chunks = reranker.rerank(chunks, gt.query)[:k]
                rerank_ms = (time.perf_counter() - t1) * 1000
            rerank_latencies.append(rerank_ms)

            total_ms = search_ms + rerank_ms
            total_latencies.append(total_ms)

            result = evaluate_query(chunks, gt, k=k)
            result["embedding_ms"] = embedding_times_ms[i - 1]
            result["search_ms"] = search_ms
            result["rerank_ms"] = rerank_ms
            result["total_ms"] = total_ms
            per_query_results.append(result)

            if i % 10 == 0 or i == len(queries):
                logger.info(f"  {i}/{len(queries)} queries evaluated")

        # Aggregate metrics for positive tests
        positive = [
            r for r in per_query_results
            if not r.get("is_negative_test", False)
        ]

        if positive:
            avg_precision = sum(
                r.get(f"precision_at_{k}", 0) for r in positive
            ) / len(positive)
            avg_recall = sum(
                r.get(f"recall_at_{k}", 0) for r in positive
            ) / len(positive)
            avg_mrr = sum(
                r.get("mrr", 0) for r in positive
            ) / len(positive)
            avg_ndcg = sum(
                r.get(f"ndcg_at_{k}", 0) for r in positive
            ) / len(positive)
            avg_search_ms = sum(
                r["search_ms"] for r in per_query_results
            ) / len(per_query_results)
        else:
            avg_precision = 0.0
            avg_recall = 0.0
            avg_mrr = 0.0
            avg_ndcg = 0.0
            avg_search_ms = 0.0

        latency_stats = compute_latency_percentiles(search_latencies, "search")
        rerank_latency_stats = compute_latency_percentiles(rerank_latencies, "rerank")
        total_latency_stats = compute_latency_percentiles(total_latencies, "total")

        k_metrics = {
            "avg_precision": round(avg_precision, 4),
            "avg_recall": round(avg_recall, 4),
            "avg_mrr": round(avg_mrr, 4),
            "avg_ndcg": round(avg_ndcg, 4),
            "avg_embedding_ms": round(avg_embedding_ms, 2),
            "avg_search_ms": round(avg_search_ms, 2),
            **latency_stats,
            **rerank_latency_stats,
            **total_latency_stats,
            "positive_queries": len(positive),
            "negative_queries": len(per_query_results) - len(positive),
        }

        all_metrics[f"k_{k}"] = k_metrics
        all_per_query[f"k_{k}"] = per_query_results

        logger.info(
            f"  k={k}: precision={avg_precision:.3f} "
            f"recall={avg_recall:.3f} "
            f"MRR={avg_mrr:.3f} "
            f"nDCG={avg_ndcg:.3f}"
        )
        logger.info(
            f"  latency: p50={latency_stats['search_latency_p50_ms']:.1f}ms "
            f"p95={latency_stats['search_latency_p95_ms']:.1f}ms "
            f"p99={latency_stats['search_latency_p99_ms']:.1f}ms"
        )

    # Build summary
    summary = {
        "collection_name": collection_name,
        "vectordb_type": vectordb_type,
        "search_mode": search_mode,
        "alpha": alpha if search_mode == "hybrid" else None,
        "rerank_model": rerank_model_name,
        "retrieve_k": retrieve_k if reranker else None,
        "server_mode": server_mode,
        "index_dir": str(index_dir),
        "dataset": str(dataset_path),
        "total_queries": len(queries),
        "k_values": k_values,
        "metrics": all_metrics,
        "per_query": all_per_query,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"Results saved to {results_path}")

    if mlflow_experiment:
        _log_to_mlflow(summary, collection_name, mlflow_experiment)

    return summary


def _log_to_mlflow(
    summary: Dict[str, Any],
    collection_name: str,
    experiment_name: str,
):
    """Log evaluation results to MLflow."""
    try:
        from rag_experiments.evaluation import MLflowLogger

        mlflow_logger = MLflowLogger()

        vectordb_type = summary.get("vectordb_type", "chromadb")
        search_mode = summary.get("search_mode", "dense")
        alpha = summary.get("alpha")
        rerank_model = summary.get("rerank_model")
        retrieve_k = summary.get("retrieve_k")

        for k_key, metrics in summary["metrics"].items():
            run_id = f"{collection_name}_{k_key}"
            config = {
                "collection_name": collection_name,
                "vectordb_type": vectordb_type,
                "search_mode": search_mode,
                "k": k_key,
                "dataset": summary["dataset"],
            }
            if alpha is not None:
                config["alpha"] = alpha
            if rerank_model is not None:
                config["rerank_model"] = rerank_model
            if retrieve_k is not None:
                config["retrieve_k"] = retrieve_k
            mlflow_logger.init_experiment(
                run_id, config, project=experiment_name
            )
            mlflow_logger.log_experiment_summary(run_id, metrics)
            mlflow_logger.finish()

        logger.info(f"Logged to MLflow experiment: {experiment_name}")
    except Exception as e:
        logger.warning(f"MLflow logging failed: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Run retrieval evaluation pipeline step"
    )

    parser.add_argument(
        "--index", type=Path, required=True,
        help="Index directory (contains vector DB data)"
    )
    parser.add_argument(
        "--model", type=str, required=True,
        help="Embedding model name (e.g., BAAI/bge-large-en-v1.5)"
    )
    parser.add_argument(
        "--model-type", type=str, required=True,
        help="Embedding model type: bge or e5"
    )
    parser.add_argument(
        "--dataset", type=Path, default=DEFAULT_DATASET,
        help=f"Evaluation dataset JSON (default: {DEFAULT_DATASET})"
    )
    parser.add_argument(
        "--k", type=int, nargs="+", default=[5, 10, 20],
        help="k values to evaluate (default: 5 10 20)"
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help=f"Output directory (default: {DEFAULT_OUTPUT})"
    )
    parser.add_argument(
        "--mlflow", type=str, default=None,
        help="MLflow experiment name (omit to skip logging)"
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

    # Search mode options (Phase 4)
    parser.add_argument(
        "--search-mode", type=str, default="dense",
        choices=["dense", "bm25", "hybrid"],
        help="Search mode: dense (default), bm25, or hybrid"
    )
    parser.add_argument(
        "--alpha", type=float, default=0.5,
        help="Hybrid alpha weight (1.0=pure dense, 0.0=pure sparse, default: 0.5)"
    )
    parser.add_argument(
        "--bm25-vocab", type=str, default=None,
        help="Path to BM25 vocabulary JSON (auto-detects from index dir if omitted)"
    )

    # Reranking options (Phase 5)
    parser.add_argument(
        "--rerank-model", type=str, default=None,
        help="Reranker model name (e.g., BAAI/bge-reranker-v2-m3). Omit for no reranking"
    )
    parser.add_argument(
        "--rerank-model-type", type=str, default="cross_encoder",
        choices=["cross_encoder", "mxbai", "qwen"],
        help="Reranker model type (default: cross_encoder)"
    )
    parser.add_argument(
        "--retrieve-k", type=int, default=100,
        help="Over-retrieval count for reranking (default: 100)"
    )

    args = parser.parse_args()

    # Resolve paths
    index_dir = args.index
    if not index_dir.is_absolute():
        index_dir = PROJECT_ROOT / index_dir

    dataset_path = args.dataset
    if not dataset_path.is_absolute():
        dataset_path = PROJECT_ROOT / dataset_path

    # Derive collection name from index directory name
    collection_name = index_dir.name
    logger.info(f"Collection: {collection_name}")
    logger.info(f"VectorDB: {args.vectordb_type}")
    logger.info(f"Search mode: {args.search_mode}")
    if args.vectordb_host:
        logger.info(f"Server: {args.vectordb_host}:{args.vectordb_port}")

    # Create embedder (skip for pure BM25 mode)
    embedder = None
    if args.search_mode != "bm25":
        from scripts.pipeline.run_embedding import make_embedder
        embedder = make_embedder(
            model_type=args.model_type,
            model_name=args.model,
        )

    # Create reranker if specified (Phase 5)
    reranker_instance = None
    if args.rerank_model:
        from rag_experiments.rerankers import create_reranker as create_reranker_fn
        reranker_instance = create_reranker_fn({
            'strategy': args.rerank_model_type,
            'model': args.rerank_model,
        })
        logger.info(f"Reranker: {args.rerank_model} ({args.rerank_model_type})")

    result = run_eval_config(
        index_dir=index_dir,
        collection_name=collection_name,
        embedder=embedder,
        dataset_path=dataset_path,
        k_values=args.k,
        output_dir=args.output,
        mlflow_experiment=args.mlflow,
        vectordb_type=args.vectordb_type,
        vectordb_host=args.vectordb_host,
        vectordb_port=args.vectordb_port,
        search_mode=args.search_mode,
        alpha=args.alpha,
        bm25_vocab_path=args.bm25_vocab,
        reranker=reranker_instance,
        retrieve_k=args.retrieve_k if args.rerank_model else None,
    )

    # Print summary
    print(f"\n{'='*60}")
    print(f"Collection: {result['collection_name']}")
    print(f"VectorDB:   {result['vectordb_type']}")
    print(f"Search:     {result['search_mode']}")
    if result.get("alpha") is not None:
        print(f"Alpha:      {result['alpha']}")
    print(f"Queries:    {result['total_queries']}")
    for k_key, metrics in result["metrics"].items():
        print(f"\n  {k_key}:")
        print(f"    Precision: {metrics['avg_precision']:.3f}")
        print(f"    Recall:    {metrics['avg_recall']:.3f}")
        print(f"    MRR:       {metrics['avg_mrr']:.3f}")
        print(f"    nDCG:      {metrics['avg_ndcg']:.3f}")
        print(f"    Latency:   p50={metrics['search_latency_p50_ms']:.1f}ms "
              f"p95={metrics['search_latency_p95_ms']:.1f}ms")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
