#!/usr/bin/env python3
"""Run a synthesis evaluation experiment with LLM metrics.

Usage:
    python scripts/evaluation/run_synthesis_experiment.py \
        experiments/exp_015_phase7_openai_mini_baseline.yaml

Expected YAML format:
    experiment:
      id: exp_015_phase7_openai_mini_baseline
      name: "Phase 7: OpenAI GPT-4o-mini Baseline"
      description: "Baseline LLM synthesis experiment"

    config:
      vector_db:
        type: qdrant
        host: qdrant-server.rag-experiments-dev.svc.cluster.local
        port: 6333
        grpc_port: 6334
        prefer_grpc: true
        collection: documents

      embeddings:
        type: e5
        model: intfloat/e5-large-v2
        dimension: 1024

      chunking:
        strategy: recursive
        chunk_size: 1024
        overlap: 100

      synthesis:
        llm_provider: openai
        model_name: gpt-4o-mini
        response_mode: tree_summarize

        reranking:
          enabled: true
          strategy: sentence_transformer
          sentence_transformer_model: >
            jinaai/jina-reranker-v2-base-multilingual
          top_n: 5

    evaluation:
      dataset: data/evaluation/eval_v1_with_answers.json
      track_latency: true

      metrics:
        synthesis:
          - faithfulness
          - answer_relevance
          - hallucination_check
          - answer_quality
          - conciseness
          - source_attribution

      llm_evaluator:
        provider: anthropic
        model: claude-haiku-4.5
"""

import sys
import json
import time
import os
from pathlib import Path
from typing import Dict, Any, List  # noqa: F401
import warnings

# Suppress Pydantic warning from dependencies
# (LlamaIndex/sentence-transformers)
warnings.filterwarnings(
    'ignore',
    category=UserWarning,
    module='pydantic._internal._generate_schema'
)

# Add src to path
sys.path.insert(
    0, str(Path(__file__).parent.parent.parent / "src")
)

from rag_experiments.evaluation import (  # noqa: E402
    RetrievalExpectation,
    RetrievalMetrics,
    LLMMetrics,
    MLflowLogger
)
from rag_experiments import RAGEngine  # noqa: E402
from rag_experiments.embedders import (  # noqa: E402
    BGEEmbedder,
    E5Embedder
)
from rag_experiments.chunkers import (  # noqa: E402
    RecursiveChunker
)
from rag_experiments.vectorstores import (  # noqa: E402
    ChromaVectorStore,
    QdrantVectorStore,
    WeaviateVectorStore
)
from rag_experiments.rerankers import (  # noqa: E402
    create_reranker
)
from rag_experiments.synthesis import (  # noqa: E402
    ResponseSynthesizer
)

# LlamaIndex LLMs for evaluator
from llama_index.llms.openai import OpenAI  # noqa: E402
from llama_index.llms.anthropic import Anthropic  # noqa: E402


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
            f"  Results are still available locally "
            f"at: {local_path}"
        )
        return None


def load_config(config_path: str) -> dict:
    """Load experiment configuration from YAML file.

    Args:
        config_path: Path to YAML config file

    Returns:
        Configuration dictionary
    """
    try:
        import yaml
    except ImportError:
        print("PyYAML not installed. Run: pip install pyyaml")
        sys.exit(1)

    with open(config_path) as f:
        return yaml.safe_load(f)


def load_dataset(dataset_path: str) -> list:
    """Load evaluation dataset with expected_answer field.

    Args:
        dataset_path: Path to JSON dataset file

    Returns:
        List of query dictionaries with expected_answer
    """
    with open(dataset_path) as f:
        data = json.load(f)

    queries = []
    for query_data in data.get('queries', []):
        # Convert to dict format (keep all fields
        # including expected_answer)
        query_dict = query_data.copy()
        queries.append(query_dict)

    return queries


def initialize_rag_engine(config: dict):
    """Initialize RAG engine from config.

    Args:
        config: Configuration dictionary

    Returns:
        RAG engine instance
    """
    # Initialize embedder (factory pattern)
    embeddings_config = config['embeddings']
    embedder_type = embeddings_config.get(
        'type', 'e5'
    ).lower()

    if embedder_type == 'bge':
        embedder = BGEEmbedder(
            model_name=embeddings_config['model']
        )
    elif embedder_type == 'e5':
        embedder = E5Embedder(
            model_name=embeddings_config['model']
        )
    else:
        raise ValueError(
            f"Unsupported embedder type: {embedder_type}. "
            f"Supported: 'bge', 'e5'"
        )

    # Initialize chunker
    chunking_config = config.get('chunking', {})
    chunker = RecursiveChunker(
        chunk_size=chunking_config.get('chunk_size', 1024),
        chunk_overlap=chunking_config.get('overlap', 100)
    )

    # Initialize vectorstore
    vectorstore_config = config['vector_db']
    vectorstore_type = vectorstore_config.get(
        'type', 'qdrant'
    ).lower()

    print("=" * 80)
    print("VECTORSTORE INITIALIZATION")
    print("=" * 80)
    print(f"Type: {vectorstore_type}")
    print(f"Host: {vectorstore_config.get('host')}")
    print(f"Port: {vectorstore_config.get('port')}")
    print(
        f"Collection: {vectorstore_config.get('collection')}"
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

        print("CLIENT-SERVER MODE")

        if vectorstore_type == 'qdrant':
            grpc_port = vectorstore_config.get('grpc_port')
            prefer_grpc = vectorstore_config.get(
                'prefer_grpc', False
            )

            vectorstore = QdrantVectorStore(
                host=host,
                port=port,
                grpc_port=grpc_port,
                prefer_grpc=prefer_grpc,
                collection=collection,
                embedding_dim=embeddings_config.get(
                    'dimension', 1024
                )
            )
        elif vectorstore_type == 'chromadb':
            vectorstore = ChromaVectorStore(
                host=host,
                port=port,
                collection=collection
            )
        elif vectorstore_type == 'weaviate':
            vectorstore = WeaviateVectorStore(
                host=host,
                port=port,
                collection=collection,
                embedding_dim=embeddings_config.get(
                    'dimension', 1024
                )
            )
        else:
            raise ValueError(
                f"Unsupported vectorstore type: "
                f"{vectorstore_type}"
            )
    else:
        # File-based mode (local development)
        path = vectorstore_config.get('path', 'data/qdrant_db')
        collection = vectorstore_config.get(
            'collection', 'documents'
        )

        print("FILE-BASED MODE")
        print(f"  Path: {path}")

        if vectorstore_type == 'qdrant':
            vectorstore = QdrantVectorStore(
                path=path,
                collection=collection,
                embedding_dim=embeddings_config.get(
                    'dimension', 1024
                )
            )
        elif vectorstore_type == 'chromadb':
            vectorstore = ChromaVectorStore(
                path=path,
                collection=collection
            )
        elif vectorstore_type == 'weaviate':
            vectorstore = WeaviateVectorStore(
                path=path,
                collection=collection,
                embedding_dim=embeddings_config.get(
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

    return rag_engine, embedder


def initialize_synthesis_components(config: dict, embedder):
    """Initialize ResponseSynthesizer and LLMMetrics.

    Args:
        config: Full configuration dictionary
            (with 'config' and 'evaluation' at top level)
        embedder: Embedder instance (for LLMMetrics)

    Returns:
        tuple: (ResponseSynthesizer, LLMMetrics,
                reranker or None)
    """
    synthesis_config = config['config']['synthesis']

    # Create ResponseSynthesizer
    print("\n" + "=" * 80)
    print("SYNTHESIS INITIALIZATION")
    print("=" * 80)
    print(
        f"LLM Provider: {synthesis_config['llm_provider']}"
    )
    print(f"Model: {synthesis_config['model_name']}")
    print(
        f"Response Mode: {synthesis_config['response_mode']}"
    )

    synthesizer = ResponseSynthesizer(
        llm_provider=synthesis_config['llm_provider'],
        model_name=synthesis_config['model_name'],
        response_mode=synthesis_config['response_mode'],
        endpoint_url=synthesis_config.get('endpoint_url'),
        # Phase 7D.1: Support custom prompts
        custom_prompt=synthesis_config.get('custom_prompt')
    )
    print("ResponseSynthesizer initialized")

    # Create evaluator LLM
    evaluator_config = config['evaluation'].get(
        'llm_evaluator', {}
    )
    provider = evaluator_config.get('provider', 'anthropic')
    model = evaluator_config.get('model', 'claude-haiku-4.5')

    print(f"\nEvaluator LLM: {provider}/{model}")

    if provider == 'anthropic':
        evaluator_llm = Anthropic(model=model)
    elif provider == 'openai':
        evaluator_llm = OpenAI(model=model)
    else:
        raise ValueError(
            f"Unsupported evaluator provider: {provider}"
        )

    print("Evaluator LLM initialized")

    # Create LLMMetrics
    llm_metrics = LLMMetrics(evaluator_llm, embedder)
    print("LLMMetrics initialized")

    # Initialize reranker if enabled
    reranking_config = synthesis_config.get('reranking', {})
    reranker = None
    if reranking_config.get('enabled', False):
        print("\nReranking: ENABLED")
        print(
            f"  Strategy: {reranking_config.get('strategy')}"
        )
        print(
            f"  Top-N: {reranking_config.get('top_n', 5)}"
        )

        reranker = create_reranker(reranking_config)

        if reranker is None:
            raise RuntimeError(
                "Reranker initialization failed!"
            )

        print(
            f"Reranker initialized: "
            f"{reranker.__class__.__name__}"
        )
    else:
        print("\nReranking: DISABLED")

    print("=" * 80)

    return synthesizer, llm_metrics, reranker


def run_experiment(config_path: str):
    """Run a synthesis experiment.

    Args:
        config_path: Path to experiment config file
    """
    print("\n" + "=" * 80)
    print("Synthesis Experiment Runner (Phase 7)")
    print("=" * 80)

    # Load config
    print(f"\nLoading configuration: {config_path}")
    config = load_config(config_path)

    exp_id = config['experiment']['id']
    exp_name = config['experiment']['name']

    print(f"Experiment ID: {exp_id}")
    print(f"Name: {exp_name}")

    # Load dataset
    dataset_path = config['evaluation']['dataset']
    print(f"\nLoading dataset: {dataset_path}")
    queries = load_dataset(dataset_path)
    print(f"Total queries: {len(queries)}")

    # Get k_values list from config
    k_values = config['config']['retrieval'].get(
        'k_values', [20]
    )
    print(f"K values to test: {k_values}")

    # Initialize RAG engine
    print("\nInitializing RAG engine...")
    rag_engine, embedder = initialize_rag_engine(
        config['config']
    )

    # Initialize synthesis components
    synthesizer, llm_metrics, reranker = (
        initialize_synthesis_components(
            config,  # Pass full config
            embedder
        )
    )

    # Get enabled metrics from config
    enabled_metrics = config['evaluation'].get(
        'metrics', {}
    ).get('synthesis', [
        'faithfulness',
        'answer_relevance',
        'hallucination_check',
        'answer_quality',
        'conciseness',
        'source_attribution'
    ])
    print(f"\nEnabled synthesis metrics: {enabled_metrics}")

    # Loop over each k value
    for k in k_values:
        print("\n" + "=" * 80)
        print(f"Running experiment with k={k}")
        print("=" * 80)

        # Create experiment ID with k suffix
        exp_id_with_k = f"{exp_id}_k{k}"
        print(f"Experiment ID: {exp_id_with_k}")

        # Prepare configuration for this k value
        config_for_k = config['config'].copy()
        config_for_k['retrieval'] = {'k': k}

        # Initialize MLflow logger
        mlflow_config = config.get('mlflow', {})
        mlflow_logger = MLflowLogger()
        mlflow_logger.init_experiment(
            exp_id_with_k,
            config_for_k,
            project=mlflow_config.get(
                'project', 'rag-experiments-synthesis'
            ),
            tags=mlflow_config.get('tags', []),
            group=mlflow_config.get('group')
        )

        # Run queries
        print(
            f"\nRunning synthesis pipeline for "
            f"{len(queries)} queries..."
        )

        # Collect results for aggregation
        all_results = []

        for i, query_data in enumerate(queries, 1):
            query = query_data['query']
            print(f"\n  [{i}/{len(queries)}] {query[:70]}...")

            # A. RETRIEVAL
            # Build filter metadata
            filter_metadata = None
            if query_data.get(
                'expected_certification_filter'
            ):
                filter_metadata = {
                    'certifications':
                        query_data[
                            'expected_certification_filter'
                        ]
                }
            elif query_data.get('certification'):
                filter_metadata = {
                    'certifications':
                        query_data['certification']
                }

            # Retrieve chunks with timing
            chunks, timing = rag_engine.retrieve(
                query,
                k=k,
                filter_metadata=filter_metadata,
                return_timing=True
            )

            # B. RERANKING (if enabled)
            reranking_ms = 0.0
            if reranker is not None:
                rerank_start = time.perf_counter()
                chunks = reranker.rerank(chunks, query)
                rerank_end = time.perf_counter()
                reranking_ms = (
                    (rerank_end - rerank_start) * 1000
                )

            # C. SYNTHESIS
            synthesis_result = synthesizer.synthesize(
                query, chunks
            )
            response = synthesis_result['response']
            synthesis_metadata = synthesis_result['metadata']

            tokens = synthesis_metadata['tokens']
            cost = synthesis_metadata['cost']
            synthesis_ms = synthesis_metadata['latency_ms']

            print(f"    Response: {response[:100]}...")
            print(
                f"    Tokens: {tokens['total']} "
                f"({tokens['prompt']} prompt + "
                f"{tokens['completion']} completion)"
            )
            print(f"    Cost: ${cost['total_cost']:.4f}")
            print(
                f"    Synthesis time: {synthesis_ms:.2f}ms"
            )

            # D. LLM METRICS
            llm_metric_results = {}

            # Check test_type from dataset
            test_type = query_data.get(
                'test_type', 'positive'
            )
            is_negative_test = (
                (test_type == 'negative')
                or query_data.get('is_negative_test', False)
            )

            # For NEGATIVE tests: Only calculate
            # refusal_accuracy
            if is_negative_test:
                # Simple refusal pattern matching
                refusal_patterns = [
                    "based on the provided information, "
                    "a reliable answer cannot be given",
                    "cannot be given",
                    "not in the context",
                    "insufficient information",
                    "reliable answer cannot",
                    "not in the provided",
                    "cannot answer accurately"
                ]
                response_lower = response.lower()
                did_refuse = any(
                    pattern in response_lower
                    for pattern in refusal_patterns
                )

                # Binary metric: 1.0 if refused, 0.0 if
                # answered
                llm_metric_results['refusal_accuracy'] = (
                    1.0 if did_refuse else 0.0
                )

            # For POSITIVE tests: Calculate full quality
            # metrics
            else:
                # Faithfulness (LLM-as-judge)
                if 'faithfulness' in enabled_metrics:
                    faithfulness_score = (
                        llm_metrics.faithfulness(
                            response, chunks
                        )
                    )
                    llm_metric_results['faithfulness'] = (
                        faithfulness_score
                    )

                # Answer Relevance (semantic similarity)
                if 'answer_relevance' in enabled_metrics:
                    relevance_score = (
                        llm_metrics.answer_relevance(
                            response, query
                        )
                    )
                    llm_metric_results[
                        'answer_relevance'
                    ] = relevance_score

                # Hallucination Check (sentence-level
                # similarity)
                if 'hallucination_check' in enabled_metrics:
                    hallucination_result = (
                        llm_metrics.hallucination_check(
                            response, chunks
                        )
                    )
                    llm_metric_results[
                        'hallucination_score'
                    ] = hallucination_result['score']
                    llm_metric_results[
                        'hallucination_confidence_scores'
                    ] = hallucination_result[
                        'confidence_scores'
                    ]

                # Answer Quality (keyword matching against
                # expected_answer)
                if (
                    'answer_quality' in enabled_metrics
                    and query_data.get('expected_answer')
                ):
                    expected_answer = (
                        query_data['expected_answer']
                    )
                    quality_result = (
                        llm_metrics.answer_quality(
                            response,
                            expected_answer,
                            is_negative_test=False
                        )
                    )
                    llm_metric_results[
                        'answer_quality'
                    ] = quality_result['overall_score']
                    llm_metric_results[
                        'answer_quality_details'
                    ] = quality_result

                # Length Appropriateness (penalizes
                # verbosity, not brevity)
                if 'conciseness' in enabled_metrics:
                    # Read max_length from quality_criteria
                    max_length = query_data.get(
                        'expected_answer', {}
                    ).get(
                        'quality_criteria', {}
                    ).get('max_length', 500)
                    length_score = (
                        llm_metrics.length_appropriateness(
                            response, max_length
                        )
                    )
                    llm_metric_results[
                        'length_appropriateness'
                    ] = length_score
                    # Keep old name for backward compat
                    llm_metric_results[
                        'conciseness'
                    ] = length_score

                # Source Attribution (similarity-based
                # source usage)
                if (
                    'source_attribution'
                    in enabled_metrics
                ):
                    attribution_result = (
                        llm_metrics.source_attribution(
                            response, chunks
                        )
                    )
                    llm_metric_results[
                        'source_attribution'
                    ] = attribution_result[
                        'attribution_rate'
                    ]
                    llm_metric_results[
                        'sources_used'
                    ] = attribution_result['sources_used']

            # E. RETRIEVAL METRICS (for completeness)
            retrieval_metrics = {}
            is_negative_test = query_data.get(
                'is_negative_test', False
            )

            if is_negative_test:
                # Create RetrievalExpectation for negative
                # tests
                ground_truth = (
                    RetrievalExpectation.from_dict(
                        query_data
                    )
                )
                retrieval_metrics[
                    'false_positive_rate'
                ] = RetrievalMetrics.false_positive_rate(
                    chunks, ground_truth
                )
                retrieval_metrics[
                    'filter_effectiveness'
                ] = RetrievalMetrics.filter_effectiveness(
                    chunks, ground_truth
                )
            else:
                # Create RetrievalExpectation for positive
                # tests
                ground_truth = (
                    RetrievalExpectation.from_dict(
                        query_data
                    )
                )
                precision_with_attr = (
                    RetrievalMetrics
                    .precision_at_k_with_attribution(
                        chunks, ground_truth, k=k
                    )
                )
                retrieval_metrics[
                    f'precision_at_{k}'
                ] = precision_with_attr['precision']
                retrieval_metrics[
                    f'recall_at_{k}'
                ] = RetrievalMetrics.recall_at_k(
                    chunks, ground_truth, k=k
                )
                retrieval_metrics[
                    'mrr'
                ] = RetrievalMetrics.reciprocal_rank(
                    chunks, ground_truth
                )

            # Combine all results
            result = {
                'query': query,
                'query_type': query_data.get(
                    'query_type', 'unknown'
                ),
                'is_negative_test': is_negative_test,
                'response': response,
                'retrieved_chunks': chunks,
                # Timing
                'embedding_ms': timing['embedding_ms'],
                'search_ms': timing['search_ms'],
                'reranking_ms': reranking_ms,
                'synthesis_ms': synthesis_ms,
                'total_ms': (
                    timing['total_ms']
                    + reranking_ms
                    + synthesis_ms
                ),
                # Tokens & Costs
                'tokens_prompt': tokens['prompt'],
                'tokens_completion': tokens['completion'],
                'tokens_total': tokens['total'],
                'tokens_estimated': tokens.get(
                    'estimated', False
                ),
                'cost_prompt': cost['prompt_cost'],
                'cost_completion': cost['completion_cost'],
                'cost_total': cost['total_cost'],
                # LLM Metrics
                **llm_metric_results,
                # Retrieval Metrics
                **retrieval_metrics
            }

            all_results.append(result)

        # Save detailed per-question results to JSON
        results_dir = Path("data/experiment_results")
        results_dir.mkdir(parents=True, exist_ok=True)

        # Prepare results for JSON serialization
        serializable_results = []
        for result in all_results:
            serializable_result = result.copy()
            # Convert chunks to serializable format
            if 'retrieved_chunks' in serializable_result:
                chunks_list = serializable_result[
                    'retrieved_chunks'
                ]
                serializable_chunks = []
                for chunk in chunks_list:
                    if isinstance(chunk, dict):
                        serializable_chunks.append({
                            'id': chunk.get(
                                'id', 'unknown'
                            ),
                            'content': chunk.get(
                                'content', ''
                            ),
                            'source': chunk.get(
                                'source',
                                chunk.get(
                                    'metadata', {}
                                ).get(
                                    'source', 'unknown'
                                )
                            ),
                            'score': chunk.get(
                                'score', 0.0
                            )
                        })
                    else:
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
            results_dir / f"{exp_id_with_k}_detailed.json"
        )
        with open(detailed_results_path, 'w') as f:
            json.dump({
                'experiment_id': exp_id_with_k,
                'config': config_for_k,
                'results': serializable_results
            }, f, indent=2)

        print(
            f"\nDetailed results saved: "
            f"{detailed_results_path}"
        )

        # Upload to S3 if in K8s
        s3_config = config.get('s3', {})
        s3_bucket = s3_config.get(
            'bucket', 'certprep-docs-dev'
        )
        s3_prefix = s3_config.get(
            'prefix', f'experiments/{exp_id}/'
        )

        if os.getenv('KUBERNETES_SERVICE_HOST'):
            s3_key = (
                f"{s3_prefix}"
                f"{exp_id_with_k}_detailed.json"
            )
            s3_url = upload_to_s3(
                str(detailed_results_path),
                s3_key,
                bucket=s3_bucket
            )
            if s3_url:
                print(
                    f"Results uploaded to: {s3_url}"
                )
        else:
            print("Running locally - skipping S3 upload")

        # Aggregate metrics
        print(
            f"\nAggregating metrics for "
            f"{len(all_results)} queries..."
        )

        # Split results by test_type BEFORE averaging
        positive_results = [
            r for r in all_results
            if not r.get('is_negative_test', False)
        ]
        negative_results = [
            r for r in all_results
            if r.get('is_negative_test', False)
        ]

        # Calculate totals
        total_queries = len(all_results)
        positive_count = len(positive_results)
        negative_count = len(negative_results)

        aggregated_metrics = {
            'total_queries': total_queries,
            'positive_test_count': positive_count,
            'negative_test_count': negative_count
        }

        # POSITIVE TEST METRICS (averaged over positive
        # tests only)
        if positive_results:
            # Retrieval metrics
            aggregated_metrics[
                'positive_test/avg_precision'
            ] = sum(
                r.get(f'precision_at_{k}', 0)
                for r in positive_results
            ) / len(positive_results)
            aggregated_metrics[
                'positive_test/avg_recall'
            ] = sum(
                r.get(f'recall_at_{k}', 0)
                for r in positive_results
            ) / len(positive_results)
            aggregated_metrics[
                'positive_test/avg_mrr'
            ] = sum(
                r.get('mrr', 0)
                for r in positive_results
            ) / len(positive_results)

            # LLM quality metrics (for positive tests)
            for metric in enabled_metrics:
                metric_key = (
                    metric
                    if metric != 'hallucination_check'
                    else 'hallucination_score'
                )
                values = [
                    r.get(metric_key)
                    for r in positive_results
                    if metric_key in r
                ]
                if values:
                    avg_value = (
                        sum(values) / len(values)
                    )
                    # New format with test_type prefix
                    aggregated_metrics[
                        f'positive_test/avg_{metric_key}'
                    ] = avg_value
                    # Legacy format for backward compat
                    aggregated_metrics[
                        f'avg_{metric_key}'
                    ] = avg_value

            # Add legacy retrieval metrics for backward
            # compatibility
            aggregated_metrics['avg_precision'] = (
                aggregated_metrics[
                    'positive_test/avg_precision'
                ]
            )
            aggregated_metrics['avg_recall'] = (
                aggregated_metrics[
                    'positive_test/avg_recall'
                ]
            )
            aggregated_metrics['avg_mrr'] = (
                aggregated_metrics[
                    'positive_test/avg_mrr'
                ]
            )

        # NEGATIVE TEST METRICS (averaged over negative
        # tests only)
        if negative_results:
            # Refusal accuracy for negative tests
            refusal_values = [
                r.get('refusal_accuracy')
                for r in negative_results
                if 'refusal_accuracy' in r
            ]
            if refusal_values:
                aggregated_metrics[
                    'negative_test/refusal_accuracy'
                ] = sum(refusal_values) / len(
                    refusal_values
                )

        # Timing metrics (all queries)
        aggregated_metrics['avg_embedding_ms'] = sum(
            r['embedding_ms'] for r in all_results
        ) / len(all_results)
        aggregated_metrics['avg_search_ms'] = sum(
            r['search_ms'] for r in all_results
        ) / len(all_results)
        aggregated_metrics['avg_reranking_ms'] = sum(
            r['reranking_ms'] for r in all_results
        ) / len(all_results)
        aggregated_metrics['avg_synthesis_ms'] = sum(
            r['synthesis_ms'] for r in all_results
        ) / len(all_results)
        aggregated_metrics['avg_total_ms'] = sum(
            r['total_ms'] for r in all_results
        ) / len(all_results)

        # Cost metrics (all queries)
        aggregated_metrics['total_tokens'] = sum(
            r['tokens_total'] for r in all_results
        )
        aggregated_metrics['total_cost_usd'] = sum(
            r['cost_total'] for r in all_results
        )
        aggregated_metrics['avg_cost_per_query'] = (
            aggregated_metrics['total_cost_usd']
            / len(all_results)
        )

        # Print summary
        print("\n" + "=" * 80)
        print("EXPERIMENT SUMMARY")
        print("=" * 80)
        print(f"Total Queries: {total_queries}")
        print(f"  Positive Tests: {positive_count}")
        print(f"  Negative Tests: {negative_count}")

        # Positive test metrics
        if positive_results:
            print(
                f"\n--- POSITIVE TEST METRICS "
                f"(n={positive_count}) ---"
            )
            print(
                f"Avg Precision@{k}: "
                f"{aggregated_metrics['positive_test/avg_precision']:.3f}"
            )
            print(
                f"Avg Recall@{k}: "
                f"{aggregated_metrics['positive_test/avg_recall']:.3f}"
            )
            print(
                f"Avg MRR: "
                f"{aggregated_metrics['positive_test/avg_mrr']:.3f}"
            )

            for metric in enabled_metrics:
                normalized_metric = (
                    metric
                    if metric != 'hallucination_check'
                    else 'hallucination_score'
                )
                metric_key = (
                    f"positive_test/"
                    f"avg_{normalized_metric}"
                )
                if metric_key in aggregated_metrics:
                    label = normalized_metric.replace(
                        '_', ' '
                    ).title()
                    print(
                        f"Avg {label}: "
                        f"{aggregated_metrics[metric_key]:.3f}"
                    )

        # Negative test metrics
        if negative_results:
            print(
                f"\n--- NEGATIVE TEST METRICS "
                f"(n={negative_count}) ---"
            )
            refusal_key = 'negative_test/refusal_accuracy'
            if refusal_key in aggregated_metrics:
                print(
                    f"Refusal Accuracy: "
                    f"{aggregated_metrics[refusal_key]:.3f}"
                )

        # Timing and cost (all queries)
        print("\n--- PERFORMANCE METRICS ---")
        print(
            f"Avg Embedding Time: "
            f"{aggregated_metrics['avg_embedding_ms']:.2f}ms"
        )
        print(
            f"Avg Search Time: "
            f"{aggregated_metrics['avg_search_ms']:.2f}ms"
        )
        print(
            f"Avg Reranking Time: "
            f"{aggregated_metrics['avg_reranking_ms']:.2f}ms"
        )
        print(
            f"Avg Synthesis Time: "
            f"{aggregated_metrics['avg_synthesis_ms']:.2f}ms"
        )
        print(
            f"Avg Total Time: "
            f"{aggregated_metrics['avg_total_ms']:.2f}ms"
        )
        print(
            f"\nTotal Tokens: "
            f"{aggregated_metrics['total_tokens']:,}"
        )
        print(
            f"Total Cost: "
            f"${aggregated_metrics['total_cost_usd']:.4f}"
        )
        print(
            f"Avg Cost/Query: "
            f"${aggregated_metrics['avg_cost_per_query']:.4f}"
        )
        print("=" * 80)

        # Log to MLflow
        mlflow_logger.log_experiment_summary(
            exp_id_with_k, aggregated_metrics
        )

        # Finalize MLflow
        print("\nFinalizing MLflow experiment...")
        mlflow_logger.finish()

        print(
            f"\nExperiment complete: {exp_id_with_k}"
        )

    print("\n" + "=" * 80)
    print(f"All experiments complete for k_values: {k_values}")
    print("=" * 80)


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
