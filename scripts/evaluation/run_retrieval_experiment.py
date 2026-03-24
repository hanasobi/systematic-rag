#!/usr/bin/env python3
"""Run a retrieval evaluation experiment.

Usage:
    python scripts/run_retrieval_experiment.py experiments/exp_001_baseline.yaml

Expected YAML format:
    experiment:
      id: exp_001
      name: "Baseline: ChromaDB + BGE-Large"
      description: "Current production configuration"

    config:
      # Client-server mode (connects to remote vector store server)
      vectorstore:
        type: chromadb  # or qdrant
        host: chromadb-server.rag-experiments-dev.svc.cluster.local
        port: 8000  # 8000 for ChromaDB, 6333 for Qdrant
        collection: documents

      # OR file-based mode (local development)
      # vectorstore:
      #   type: chromadb  # or qdrant
      #   path: data/chroma_db  # or data/qdrant_db
      #   collection: documents

      embedder:
        type: bge
        model: BAAI/bge-large-en-v1.5

      chunking:
        chunk_size: 512
        overlap: 50

      retrieval:
        k: 10

    evaluation:
      dataset: data/evaluation/eval_v1.json
"""

import sys
import json
import time
import os
from pathlib import Path
from rag_experiments.evaluation import MLflowLogger
import warnings


# Suppress Pydantic warning from dependencies
# (LlamaIndex/sentence-transformers)
# Our code is Pydantic v2 compliant - this warning is from outdated
# dependencies
warnings.filterwarnings(
    'ignore',
    category=UserWarning,
    module='pydantic._internal._generate_schema'
)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag_experiments.evaluation import (  # noqa: E402, F401
    RetrievalExpectation,
    RetrievalMetrics,
    PerformanceMetrics
)
from rag_experiments import RAGEngine  # noqa: E402
from rag_experiments.embedders import BGEEmbedder, E5Embedder  # noqa: E402
from rag_experiments.chunkers import RecursiveChunker  # noqa: E402
from rag_experiments.vectorstores import (  # noqa: E402
    ChromaVectorStore,
    QdrantVectorStore,
    WeaviateVectorStore
)
from rag_experiments.rerankers import create_reranker  # noqa: E402


def upload_to_s3(
    local_path: str,
    s3_path: str,
    bucket: str = "certprep-docs-dev"
):
    """Upload file to S3.

    Args:
        local_path: Local file path
        s3_path: S3 key (path within bucket)
        bucket: S3 bucket name
    """
    try:
        import boto3
        s3_client = boto3.client('s3')
        s3_client.upload_file(local_path, bucket, s3_path)
        print(f"Uploaded to s3://{bucket}/{s3_path}")
        return f"s3://{bucket}/{s3_path}"
    except Exception as e:
        print(f"Failed to upload to S3: {e}")
        print(
            f"  Results are still available locally at: {local_path}"
        )
        return None


def load_config(config_path: str) -> dict:
    """Load experiment configuration from YAML file.

    Args:
        config_path: Path to YAML config file

    Returns:
        Configuration dictionary

    Note:
        Requires PyYAML: pip install pyyaml
    """
    try:
        import yaml
    except ImportError:
        print("PyYAML not installed. Run: pip install pyyaml")
        sys.exit(1)

    with open(config_path) as f:
        return yaml.safe_load(f)


def load_dataset(dataset_path: str) -> list:
    """Load evaluation dataset.

    Args:
        dataset_path: Path to JSON dataset file

    Returns:
        List of RetrievalExpectation objects
    """
    with open(dataset_path) as f:
        data = json.load(f)

    queries = []
    for query_data in data.get('queries', []):
        queries.append(RetrievalExpectation.from_dict(query_data))

    return queries


def initialize_rag_engine(config: dict):
    """Initialize RAG engine from config.

    Args:
        config: Configuration dictionary

    Returns:
        RAG engine instance
    """
    # Initialize embedder (factory pattern)
    embedder_config = config['embedder']
    embedder_type = embedder_config.get('type', 'bge').lower()

    if embedder_type == 'bge':
        embedder = BGEEmbedder(model_name=embedder_config['model'])
    elif embedder_type == 'e5':
        embedder = E5Embedder(model_name=embedder_config['model'])
    else:
        raise ValueError(
            f"Unsupported embedder type: {embedder_type}. "
            f"Supported: 'bge', 'e5'"
        )

    # Initialize chunker
    chunking_config = config.get('chunking', {})
    chunker = RecursiveChunker(
        chunk_size=chunking_config.get('chunk_size', 512),
        chunk_overlap=chunking_config.get('overlap', 50)
    )

    # Initialize vectorstore
    vectorstore_config = config['vectorstore']
    vectorstore_type = vectorstore_config.get(
        'type', 'chromadb'
    ).lower()

    print("=" * 80)
    print("VECTORSTORE INITIALIZATION DEBUG")
    print("=" * 80)
    print(f"Config received: {vectorstore_config}")
    print(f"Vectorstore type: {vectorstore_type}")
    print(f"Host from config: {vectorstore_config.get('host')}")
    print(f"Port from config: {vectorstore_config.get('port')}")
    print(f"Path from config: {vectorstore_config.get('path')}")
    print(
        f"Collection from config: "
        f"{vectorstore_config.get('collection')}"
    )
    print("=" * 80)

    # Client-server mode (host and port provided)
    if (
        vectorstore_config.get('host')
        and vectorstore_config.get('port')
    ):
        host = vectorstore_config['host']
        port = vectorstore_config['port']
        collection = vectorstore_config.get(
            'collection', 'documents'
        )

        print("CLIENT-SERVER MODE DETECTED")
        print(f"  Type: {vectorstore_type}")
        print(f"  Host: {host}")
        print(f"  Port: {port}")
        print(f"  Collection: {collection}")
        print("=" * 80)

        if vectorstore_type == 'qdrant':
            grpc_port = vectorstore_config.get('grpc_port')
            prefer_grpc = vectorstore_config.get(
                'prefer_grpc', False
            )

            if grpc_port and prefer_grpc:
                print(
                    f"Creating QdrantVectorStore with "
                    f"host={host}, port={port}, "
                    f"grpc_port={grpc_port}, "
                    f"prefer_grpc=True, "
                    f"collection={collection}"
                )
            else:
                print(
                    f"Creating QdrantVectorStore with "
                    f"host={host}, port={port}, "
                    f"collection={collection}"
                )

            vectorstore = QdrantVectorStore(
                host=host,
                port=port,
                grpc_port=grpc_port,
                prefer_grpc=prefer_grpc,
                collection=collection,
                embedding_dim=embedder_config.get(
                    'dimension', 1024
                )
            )
        elif vectorstore_type == 'chromadb':
            print(
                f"Creating ChromaVectorStore with "
                f"host={host}, port={port}, "
                f"collection={collection}"
            )
            vectorstore = ChromaVectorStore(
                host=host,
                port=port,
                collection=collection
            )
        elif vectorstore_type == 'weaviate':
            print(
                f"Creating WeaviateVectorStore with "
                f"host={host}, port={port}, "
                f"collection={collection}"
            )
            vectorstore = WeaviateVectorStore(
                host=host,
                port=port,
                collection=collection,
                embedding_dim=embedder_config.get(
                    'dimension', 1024
                )
            )
        else:
            raise ValueError(
                f"Unsupported vectorstore type: "
                f"{vectorstore_type}"
            )

    # File-based mode (path provided or default)
    else:
        default_path = (
            'data/chroma_db'
            if vectorstore_type == 'chromadb'
            else 'data/qdrant_db'
        )
        path = vectorstore_config.get('path', default_path)
        collection = vectorstore_config.get(
            'collection', 'documents'
        )

        print("FILE-BASED MODE DETECTED")
        print(f"  Type: {vectorstore_type}")
        print(f"  Path: {path}")
        print(f"  Collection: {collection}")
        print("=" * 80)

        if vectorstore_type == 'qdrant':
            print(
                f"Creating QdrantVectorStore with "
                f"path={path}, collection={collection}"
            )
            vectorstore = QdrantVectorStore(
                path=path,
                collection=collection,
                embedding_dim=embedder_config.get(
                    'dimension', 1024
                )
            )
        elif vectorstore_type == 'chromadb':
            print(
                f"Creating ChromaVectorStore with "
                f"path={path}, collection={collection}"
            )
            vectorstore = ChromaVectorStore(
                path=path,
                collection=collection
            )
        elif vectorstore_type == 'weaviate':
            print(
                f"Creating WeaviateVectorStore with "
                f"path={path}, collection={collection}"
            )
            vectorstore = WeaviateVectorStore(
                path=path,
                collection=collection,
                embedding_dim=embedder_config.get(
                    'dimension', 1024
                )
            )
        else:
            raise ValueError(
                f"Unsupported vectorstore type: "
                f"{vectorstore_type}"
            )

    # Create RAG engine
    rag_engine = RAGEngine(
        embedder=embedder,
        chunker=chunker,
        vectorstore=vectorstore
    )

    return rag_engine


def run_experiment(config_path: str):
    """Run a retrieval experiment.

    Args:
        config_path: Path to experiment config file
    """
    print("\n" + "=" * 70)
    print("Retrieval Experiment Runner")
    print("=" * 70)

    # Load config
    print(f"\nLoading configuration: {config_path}")
    config = load_config(config_path)

    base_exp_id = config['experiment']['id']
    exp_name = config['experiment']['name']

    print(f"Base Experiment ID: {base_exp_id}")
    print(f"Name: {exp_name}")

    # Load dataset
    dataset_path = config['evaluation']['dataset']
    print(f"\nLoading dataset: {dataset_path}")
    queries = load_dataset(dataset_path)
    print(f"Total queries: {len(queries)}")

    # Get k_values list from config
    k_values = config['config']['retrieval'].get('k_values', [10])
    print(f"K values to test: {k_values}")

    # Initialize RAG engine once (reused for all k values)
    print("\nInitializing RAG engine...")
    rag_engine = initialize_rag_engine(config['config'])

    # Initialize reranker if enabled
    reranking_config = config['config'].get('reranking', {})
    reranker = None
    if reranking_config.get('enabled', False):
        print("\n" + "=" * 70)
        print("RERANKING INITIALIZATION")
        print("=" * 70)
        print(
            f"Config strategy: "
            f"{reranking_config.get('strategy', 'unknown')}"
        )

        reranker = create_reranker(reranking_config)

        # Verify reranker was created successfully
        if reranker is None:
            raise RuntimeError(
                "Reranker initialization failed - returned None!"
            )

        # Log actual reranker object properties (not config!)
        print("Reranker created successfully")
        print(f"  Class: {reranker.__class__.__name__}")
        print(f"  Model: {reranker.model}")
        print(f"  Top-N: {reranker.top_n}")
        print("=" * 70)
    else:
        print("\n" + "=" * 70)
        print("RERANKING: DISABLED")
        print("=" * 70)

    # Loop over each k value
    for k in k_values:
        print("\n" + "=" * 70)
        print(f"Running experiment with k={k}")
        print("=" * 70)

        # Create experiment ID with k suffix
        exp_id = f"{base_exp_id}_k{k}"
        print(f"Experiment ID: {exp_id}")

        # Prepare configuration for this k value
        config_for_k = config['config'].copy()
        config_for_k['retrieval'] = {'k': k}

        # Initialize MLflow logger with config from YAML
        mlflow_config = config.get('mlflow', {})
        mlflow_logger = MLflowLogger()
        mlflow_logger.init_experiment(
            exp_id,
            config_for_k,
            project=mlflow_config.get(
                'project', 'rag-experiments'
            ),
            tags=mlflow_config.get('tags', []),
            group=mlflow_config.get('group')
        )

        # Run queries with this k value
        print(f"\nRunning queries with k={k}...")

        # Collect results for aggregation
        all_results = []

        for i, ground_truth in enumerate(queries, 1):
            print(
                f"  {i}/{len(queries)}: "
                f"{ground_truth.query[:50]}..."
            )

            # Build filter metadata for certification filtering
            filter_metadata = None
            if ground_truth.expected_certification_filter:
                filter_metadata = {
                    'certifications':
                        ground_truth.expected_certification_filter
                }
            elif ground_truth.certification:
                filter_metadata = {
                    'certifications': ground_truth.certification
                }

            # Retrieve chunks with component-level timing
            chunks, timing = rag_engine.retrieve(
                ground_truth.query,
                k=k,
                filter_metadata=filter_metadata,
                return_timing=True
            )

            # Apply reranking if enabled
            reranking_ms = 0.0
            if reranker is not None:
                rerank_start = time.perf_counter()
                chunks = reranker.rerank(
                    chunks, ground_truth.query
                )
                rerank_end = time.perf_counter()
                reranking_ms = (
                    (rerank_end - rerank_start) * 1000
                )

            # Legacy latency fields (for backwards compat)
            latency = {
                'p50_ms': timing['total_ms'],
                'p95_ms': timing['total_ms'],
                'stddev_ms': 0.0
            }

            # Compute metrics
            result = {
                'query': ground_truth.query,
                'query_type': ground_truth.query_type,
                'is_negative_test': ground_truth.is_negative_test,
                'retrieved_chunks': chunks,
                # Legacy latency fields (for backwards compat)
                'vectorstore_p50_ms': latency['p50_ms'],
                'vectorstore_p95_ms': latency['p95_ms'],
                'vectorstore_stddev_ms': latency['stddev_ms'],
                # Component-level latency (new)
                'embedding_ms': timing['embedding_ms'],
                'search_ms': timing['search_ms'],
                'reranking_ms': reranking_ms,
                'total_ms': timing['total_ms']
            }

            if ground_truth.is_negative_test:
                # Negative test metrics
                result['false_positive_rate'] = (
                    RetrievalMetrics.false_positive_rate(
                        chunks, ground_truth
                    )
                )
                result['filter_effectiveness'] = (
                    RetrievalMetrics.filter_effectiveness(
                        chunks, ground_truth
                    )
                )
                # No attribution for negative tests
                result['attribution_source'] = None
                result['attribution_keyword'] = None
                result['attribution_semantic'] = None
                result['attribution_none'] = None
            else:
                # Positive test metrics WITH attribution
                precision_with_attr = (
                    RetrievalMetrics
                    .precision_at_k_with_attribution(
                        chunks, ground_truth, k=k
                    )
                )

                # Extract precision value and attribution
                result[f'precision_at_{k}'] = (
                    precision_with_attr['precision']
                )
                result['attribution_source'] = (
                    precision_with_attr['attribution']['source']
                )
                result['attribution_keyword'] = (
                    precision_with_attr['attribution']['keyword']
                )
                result['attribution_semantic'] = (
                    precision_with_attr['attribution']['semantic']
                )
                result['attribution_none'] = (
                    precision_with_attr['attribution']['none']
                )

                # Other metrics (no attribution tracking)
                result[f'recall_at_{k}'] = (
                    RetrievalMetrics.recall_at_k(
                        chunks, ground_truth, k=k
                    )
                )
                result['mrr'] = (
                    RetrievalMetrics.reciprocal_rank(
                        chunks, ground_truth
                    )
                )
                result[f'ndcg_at_{k}'] = (
                    RetrievalMetrics.ndcg_at_k(
                        chunks, ground_truth, k=k
                    )
                )
                result['source_coverage'] = (
                    RetrievalMetrics.source_coverage(
                        chunks, ground_truth
                    )
                )

            # Collect result for aggregation
            all_results.append(result)

        # Save detailed per-question results to JSON
        results_dir = Path("data/experiment_results")
        results_dir.mkdir(parents=True, exist_ok=True)

        # Prepare results for JSON serialization
        # (remove non-serializable objects)
        serializable_results = []
        for result in all_results:
            serializable_result = result.copy()
            # Convert chunks to serializable format
            if 'retrieved_chunks' in serializable_result:
                chunks = serializable_result['retrieved_chunks']
                serializable_chunks = []
                for chunk in chunks:
                    # Handle both chunk objects and dicts
                    if isinstance(chunk, dict):
                        serializable_chunks.append({
                            'id': chunk.get('id', 'unknown'),
                            'content': chunk.get(
                                'content', ''
                            ),
                            'source': chunk.get(
                                'source',
                                chunk.get(
                                    'metadata', {}
                                ).get('source', 'unknown')
                            ),
                            'score': chunk.get('score', 0.0)
                        })
                    else:
                        # Chunk object
                        serializable_chunks.append({
                            'id': getattr(
                                chunk, 'id', 'unknown'
                            ),
                            'content': getattr(
                                chunk, 'content', ''
                            ),
                            'source': getattr(
                                chunk, 'metadata', {}
                            ).get('source', 'unknown'),
                            'score': getattr(
                                chunk, 'score', 0.0
                            )
                        })
                serializable_result[
                    'retrieved_chunks'
                ] = serializable_chunks
            serializable_results.append(serializable_result)

        detailed_results_path = (
            results_dir / f"{exp_id}_detailed.json"
        )
        with open(detailed_results_path, 'w') as f:
            json.dump({
                'experiment_id': exp_id,
                'config': config_for_k,
                'results': serializable_results
            }, f, indent=2)

        print(
            f"\nDetailed results saved locally: "
            f"{detailed_results_path}"
        )

        # Upload to S3 if running in K8s
        if os.getenv('KUBERNETES_SERVICE_HOST'):
            s3_key = (
                f"experiment_results/{exp_id}_detailed.json"
            )
            s3_url = upload_to_s3(
                str(detailed_results_path), s3_key
            )
            if s3_url:
                print(
                    f"Detailed results persisted to: {s3_url}"
                )
        else:
            print("Running locally - skipping S3 upload")

        # Aggregate metrics across all queries
        print(
            f"\nAggregating metrics for "
            f"{len(all_results)} queries..."
        )

        # Filter positive test results for quality metrics
        positive_results = [
            r for r in all_results
            if not r.get('is_negative_test', False)
        ]

        # Calculate averages for positive tests
        total_queries = len(all_results)
        failed_queries = total_queries - len(positive_results)

        if positive_results:
            avg_precision = sum(
                r.get(f'precision_at_{k}', 0)
                for r in positive_results
            ) / len(positive_results)
            avg_recall = sum(
                r.get(f'recall_at_{k}', 0)
                for r in positive_results
            ) / len(positive_results)
            avg_mrr = sum(
                r.get('mrr', 0) for r in positive_results
            ) / len(positive_results)
            avg_ndcg = sum(
                r.get(f'ndcg_at_{k}', 0)
                for r in positive_results
            ) / len(positive_results)
        else:
            avg_precision = 0.0
            avg_recall = 0.0
            avg_mrr = 0.0
            avg_ndcg = 0.0

        # Calculate average latencies across all queries
        avg_embedding_ms = sum(
            r['embedding_ms'] for r in all_results
        ) / len(all_results)
        avg_search_ms = sum(
            r['search_ms'] for r in all_results
        ) / len(all_results)
        avg_reranking_ms = sum(
            r['reranking_ms'] for r in all_results
        ) / len(all_results)

        # Log aggregated metrics to MLflow
        aggregated_metrics = {
            'avg_precision': avg_precision,
            'avg_recall': avg_recall,
            'avg_mrr': avg_mrr,
            'avg_ndcg': avg_ndcg,
            'avg_embedding_ms': avg_embedding_ms,
            'avg_search_ms': avg_search_ms,
            'avg_reranking_ms': avg_reranking_ms,
            'total_queries': total_queries,
            'failed_queries': failed_queries
        }

        print(f"  Precision @ {k}: {avg_precision:.3f}")
        print(f"  Recall @ {k}: {avg_recall:.3f}")
        print(f"  MRR: {avg_mrr:.3f}")
        print(f"  NDCG @ {k}: {avg_ndcg:.3f}")
        print(
            f"  Avg Embedding Time: {avg_embedding_ms:.2f}ms"
        )
        print(f"  Avg Search Time: {avg_search_ms:.2f}ms")
        print(
            f"  Avg Reranking Time: {avg_reranking_ms:.2f}ms"
        )

        mlflow_logger.log_experiment_summary(
            exp_id, aggregated_metrics
        )

        # Finalize MLflow experiment for this k value
        print(
            f"\nFinalizing MLflow experiment for k={k}..."
        )
        mlflow_logger.finish()

        print("\n" + "=" * 70)
        print(f"Experiment Complete for k={k}")
        print("=" * 70)
        print("\nResults logged to MLflow")
        print(f"   Experiment ID: {exp_id}")

    # All k values processed
    print("\n" + "=" * 70)
    print(f"All experiments complete for k_values: {k_values}")
    print("=" * 70)


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)

    config_path = sys.argv[1]

    if not Path(config_path).exists():
        print(f"Config file not found: {config_path}")
        sys.exit(1)

    run_experiment(config_path)


if __name__ == "__main__":
    main()
