#!/usr/bin/env python3
"""Synthesis evaluation pipeline: Retrieve chunks, synthesize responses, evaluate quality.

Evaluates response synthesis quality by:
1. Retrieving top-k chunks from a vector store (frozen retrieval baseline)
2. Generating responses using ResponseSynthesizer (configurable mode/temp/prompt)
3. Evaluating with embedding-based metrics (relevance, hallucination, attribution)

Usage:
    python scripts/pipeline/run_synthesis_eval.py \
        --index data/processed/indexes/recursive_1024_100__e5-large-v2 \
        --model intfloat/e5-large-v2 --model-type e5 \
        --vectordb-type qdrant --vectordb-host qdrant.ml-models.svc.cluster.local \
        --response-mode tree_summarize --temperature 0.0 --prompt-variant standard
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional

import numpy as np

# Add paths for imports
PROJECT_ROOT_PATH = str(Path(__file__).parent.parent.parent)
sys.path.insert(0, str(Path(PROJECT_ROOT_PATH) / "src"))
sys.path.insert(0, PROJECT_ROOT_PATH)

from rag_experiments.vectorstores.factory import (  # noqa: E402
    create_vectorstore,
    SUPPORTED_DB_TYPES,
)
from rag_experiments.evaluation.llm_metrics import LLMMetrics, CostTracker  # noqa: E402
from rag_experiments.evaluation.mlflow_logger import MLflowLogger  # noqa: E402
from rag_experiments.synthesis.response_synthesizer import ResponseSynthesizer  # noqa: E402
from rag_experiments.synthesis.prompt_templates import (  # noqa: E402
    PROMPT_TEMPLATES,
    PROMPT_MAX_LENGTHS,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "evaluation" / "results"
DEFAULT_DATASET = PROJECT_ROOT / "data" / "evaluation" / "aws_cert_eval_v1.json"


def compute_keyword_coverage(response: str, keywords: List[str]) -> float:
    """Compute fraction of expected keywords found in the response.

    Case-insensitive substring matching for each keyword/phrase.

    Args:
        response: Generated response text
        keywords: List of expected keywords or phrases

    Returns:
        Float 0.0-1.0 (1.0 = all keywords found).
        Returns 1.0 for empty keywords list (vacuously true).
    """
    if not keywords:
        return 1.0
    if not response:
        return 0.0
    response_lower = response.lower()
    found = sum(1 for kw in keywords if kw.lower() in response_lower)
    return float(found / len(keywords))


def build_synthesis_results_filename(
    response_mode: str,
    temperature: float,
    prompt_variant: str,
    llm_provider: str = "openai",
    llm_model: str = "gpt-4o-mini",
) -> str:
    """Build filename for synthesis evaluation results.

    Format: synthesis__{mode}__t{temp}__{variant}__{provider}_{model}_eval.json

    Args:
        response_mode: Synthesis mode (tree_summarize, refine, compact)
        temperature: LLM sampling temperature
        prompt_variant: Prompt template variant (standard, concise, detailed)
        llm_provider: LLM provider (default: openai)
        llm_model: LLM model name (default: gpt-4o-mini)

    Returns:
        Filename string
    """
    model_safe = llm_model.replace("/", "-").replace(".", "-")
    return (
        f"synthesis__{response_mode}__t{temperature}__{prompt_variant}"
        f"__{llm_provider}_{model_safe}_eval.json"
    )


def run_synthesis_eval(
    index_dir: Path,
    collection_name: str,
    embedder,
    dataset_path: Path,
    k: int = 5,
    output_dir: Path = DEFAULT_OUTPUT,
    mlflow_experiment: Optional[str] = None,
    vectordb_type: str = "qdrant",
    vectordb_host: Optional[str] = None,
    vectordb_port: Optional[int] = None,
    response_mode: str = "tree_summarize",
    temperature: float = 0.0,
    prompt_variant: str = "standard",
    llm_provider: str = "openai",
    llm_model: str = "gpt-4o-mini",
    evaluator_llm=None,
    vllm_endpoint: Optional[str] = None,
    gpu_hourly_rate: float = 0.98,
    enable_faithfulness: bool = False,
) -> Dict[str, Any]:
    """Run synthesis evaluation pipeline.

    Retrieves top-k chunks, synthesizes a response, and evaluates quality
    for each query in the dataset.

    Args:
        index_dir: Directory containing the vector DB
        collection_name: Vector DB collection name
        embedder: Embedder for query embedding and evaluation metrics
        dataset_path: Path to evaluation dataset JSON
        k: Number of chunks to retrieve (default: 5)
        output_dir: Directory for output JSON
        mlflow_experiment: MLflow experiment name (None to skip)
        vectordb_type: Vector DB type (default: qdrant)
        vectordb_host: Server hostname (None for embedded mode)
        vectordb_port: Server port
        response_mode: Synthesis mode (tree_summarize, refine, compact)
        temperature: LLM temperature (0.0 = deterministic)
        prompt_variant: Prompt template (standard, concise, detailed)
        llm_provider: LLM provider (default: openai)
        llm_model: LLM model name (default: gpt-4o-mini)
        evaluator_llm: LLM instance for faithfulness evaluation
        vllm_endpoint: vLLM server endpoint URL (required when llm_provider='vllm')
        gpu_hourly_rate: GPU hourly cost for vLLM pricing (default: 0.98)
        enable_faithfulness: Enable LLM-as-judge faithfulness metric (default: False)

    Returns:
        Dict with per_query results, aggregated metrics, and config metadata
    """
    index_dir = Path(index_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load evaluation dataset
    with open(dataset_path) as f:
        dataset = json.load(f)
    queries = dataset.get("queries", [])

    logger.info(f"Loaded {len(queries)} queries from {dataset_path}")
    logger.info(
        f"Synthesis: mode={response_mode}, temp={temperature}, "
        f"prompt={prompt_variant}"
    )
    logger.info(f"LLM: {llm_provider}/{llm_model}")

    # Create vector store
    server_mode = vectordb_host is not None
    db_path = None
    if not server_mode:
        db_dir = index_dir / f"{vectordb_type}_db"
        if db_dir.exists():
            db_path = str(db_dir)

    store = create_vectorstore(
        db_type=vectordb_type,
        collection=collection_name,
        path=db_path,
        host=vectordb_host,
        port=vectordb_port,
    )

    # Create ResponseSynthesizer
    prompt_tmpl = PROMPT_TEMPLATES.get(prompt_variant, PROMPT_TEMPLATES["standard"])
    custom_prompt = getattr(prompt_tmpl, "template", str(prompt_tmpl))
    synthesizer = ResponseSynthesizer(
        llm_provider=llm_provider,
        model_name=llm_model,
        response_mode=response_mode,
        temperature=temperature if temperature > 0.0 else None,
        custom_prompt=custom_prompt,
        endpoint_url=vllm_endpoint,
        gpu_hourly_rate=gpu_hourly_rate,
    )

    # Create LLMMetrics evaluator
    llm_metrics = LLMMetrics(evaluator_llm, embedder)

    # Process each query
    per_query_results: List[Dict[str, Any]] = []
    failed_count = 0
    total_tokens = 0
    total_cost = 0.0
    synthesis_times: List[float] = []
    keyword_coverages: List[float] = []
    answer_relevances: List[float] = []
    hallucination_scores: List[float] = []
    source_attributions: List[float] = []
    faithfulness_scores: List[float] = []

    for i, q in enumerate(queries, 1):
        query_text = q["query"]
        is_negative = q.get("is_negative_test", False)
        keywords = q.get("must_contain_keywords", [])

        qr: Dict[str, Any] = {
            "query": query_text,
            "is_negative_test": is_negative,
            "error": None,
        }

        try:
            # Step 1: Retrieve top-k chunks
            query_emb = embedder.embed(query_text, query_mode=True)
            chunks = store.query(query_emb, k=k)

            # Step 2: Synthesize response
            synth_result = synthesizer.synthesize(query_text, chunks)

            # Extract response and metadata
            # Handle both real ResponseSynthesizer (nested) and simplified formats
            response_text = synth_result.get("response", "")
            if "metadata" in synth_result:
                meta = synth_result["metadata"]
                prompt_tokens = meta["tokens"]["prompt"]
                completion_tokens = meta["tokens"]["completion"]
                q_total_tokens = meta["tokens"]["total"]
                synthesis_ms = meta["latency_ms"]
                q_cost = meta.get("cost", {}).get("total_cost", 0.0)
            else:
                prompt_tokens = synth_result.get("prompt_tokens", 0)
                completion_tokens = synth_result.get("completion_tokens", 0)
                q_total_tokens = synth_result.get("total_tokens", 0)
                synthesis_ms = synth_result.get("synthesis_ms", 0.0)
                # Calculate cost from CostTracker
                q_cost = 0.0
                if prompt_tokens > 0:
                    try:
                        cost_info = CostTracker.calculate_cost(
                            llm_model, prompt_tokens, completion_tokens
                        )
                        q_cost = cost_info.get("total_cost", 0.0)
                    except (ValueError, KeyError):
                        pass

            qr["response"] = response_text
            qr["synthesis_ms"] = synthesis_ms

            total_tokens += q_total_tokens
            total_cost += q_cost
            synthesis_times.append(synthesis_ms)

            # Step 3: Evaluate (only for positive tests)
            if not is_negative:
                kw_cov = compute_keyword_coverage(response_text, keywords)
                qr["keyword_coverage"] = kw_cov
                keyword_coverages.append(kw_cov)

                ans_rel = llm_metrics.answer_relevance(response_text, query_text)
                qr["answer_relevance"] = ans_rel
                answer_relevances.append(ans_rel)

                hall_result = llm_metrics.hallucination_check(
                    response_text, chunks
                )
                hall_score = (
                    hall_result.get("score", 0.0)
                    if isinstance(hall_result, dict)
                    else 0.0
                )
                qr["hallucination_score"] = hall_score
                hallucination_scores.append(hall_score)

                src_result = llm_metrics.source_attribution(
                    response_text, chunks
                )
                attr_rate = (
                    src_result.get("attribution_rate", 0.0)
                    if isinstance(src_result, dict)
                    else 0.0
                )
                qr["source_attribution"] = attr_rate
                source_attributions.append(attr_rate)

                if enable_faithfulness:
                    faith_score = llm_metrics.faithfulness(
                        response_text, chunks
                    )
                    qr["faithfulness"] = faith_score
                    faithfulness_scores.append(faith_score)

                max_len = PROMPT_MAX_LENGTHS.get(prompt_variant, 500)
                len_score = llm_metrics.length_appropriateness(
                    response_text, max_len
                )
                qr["length_appropriate"] = len_score

        except Exception as e:
            qr["error"] = str(e)
            qr["response"] = None
            qr["synthesis_ms"] = 0.0
            failed_count += 1
            logger.warning(f"Query {i} failed: {e}")

        per_query_results.append(qr)

        if i % 10 == 0 or i == len(queries):
            logger.info(f"  {i}/{len(queries)} queries processed")

    # Aggregate metrics
    metrics: Dict[str, Any] = {
        "avg_keyword_coverage": (
            float(np.mean(keyword_coverages)) if keyword_coverages else 0.0
        ),
        "avg_answer_relevance": (
            float(np.mean(answer_relevances)) if answer_relevances else 0.0
        ),
        "avg_hallucination_score": (
            float(np.mean(hallucination_scores))
            if hallucination_scores
            else 0.0
        ),
        "avg_source_attribution": (
            float(np.mean(source_attributions))
            if source_attributions
            else 0.0
        ),
        "avg_synthesis_ms": (
            float(np.mean(synthesis_times)) if synthesis_times else 0.0
        ),
        "synthesis_p50_ms": (
            float(np.median(synthesis_times)) if synthesis_times else 0.0
        ),
        "synthesis_p95_ms": (
            float(np.percentile(synthesis_times, 95))
            if synthesis_times
            else 0.0
        ),
        "synthesis_p99_ms": (
            float(np.percentile(synthesis_times, 99))
            if synthesis_times
            else 0.0
        ),
        "total_queries": len(queries),
        "failed_queries": failed_count,
        "total_tokens": total_tokens,
        "total_cost_usd": round(total_cost, 6),
        "avg_cost_per_query": (
            round(total_cost / len(queries), 6) if queries else 0.0
        ),
    }

    if faithfulness_scores:
        metrics["avg_faithfulness"] = float(np.mean(faithfulness_scores))

    # Build result dict
    result: Dict[str, Any] = {
        "response_mode": response_mode,
        "temperature": temperature,
        "prompt_variant": prompt_variant,
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "vectordb_type": vectordb_type,
        "collection_name": collection_name,
        "total_queries": len(queries),
        "per_query": per_query_results,
        "metrics": metrics,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    # Save results JSON
    filename = build_synthesis_results_filename(
        response_mode, temperature, prompt_variant,
        llm_provider, llm_model,
    )
    results_path = output_dir / filename
    with open(results_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    logger.info(f"Results saved to {results_path}")

    # MLflow logging
    if mlflow_experiment:
        mlflow_logger = MLflowLogger()
        model_safe = llm_model.replace("/", "-").replace(".", "-")
        run_id = (
            f"synthesis_{response_mode}_t{temperature}_{prompt_variant}"
            f"_{llm_provider}_{model_safe}"
        )
        config = {
            "response_mode": response_mode,
            "temperature": temperature,
            "prompt_variant": prompt_variant,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "vectordb_type": vectordb_type,
            "k": k,
        }
        mlflow_logger.init_experiment(
            run_id, config, project=mlflow_experiment
        )
        mlflow_logger.log_experiment_summary(run_id, metrics)
        mlflow_logger.finish()

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Run synthesis evaluation pipeline"
    )

    parser.add_argument(
        "--index",
        type=Path,
        required=True,
        help="Index directory (contains vector DB data)",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Embedding model name (e.g., intfloat/e5-large-v2)",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        required=True,
        help="Embedding model type: bge or e5",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"Evaluation dataset JSON (default: {DEFAULT_DATASET})",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of chunks to retrieve (default: 5)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output directory (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--mlflow",
        type=str,
        default=None,
        help="MLflow experiment name (omit to skip logging)",
    )

    # Vector database options
    parser.add_argument(
        "--vectordb-type",
        type=str,
        default="qdrant",
        choices=list(SUPPORTED_DB_TYPES),
        help="Vector database type (default: qdrant)",
    )
    parser.add_argument(
        "--vectordb-host",
        type=str,
        default=None,
        help="Vector database server hostname (server mode)",
    )
    parser.add_argument(
        "--vectordb-port",
        type=int,
        default=None,
        help="Vector database server port (server mode)",
    )

    # Synthesis options (Phase 6)
    parser.add_argument(
        "--response-mode",
        type=str,
        default="tree_summarize",
        choices=["tree_summarize", "refine", "compact", "simple_summarize"],
        help="Response synthesis mode (default: tree_summarize)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="LLM sampling temperature (default: 0.0)",
    )
    parser.add_argument(
        "--prompt-variant",
        type=str,
        default="standard",
        choices=list(PROMPT_TEMPLATES.keys()),
        help="Prompt template variant (default: standard)",
    )
    parser.add_argument(
        "--llm-provider",
        type=str,
        default="openai",
        help="LLM provider (default: openai)",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default="gpt-4o-mini",
        help="LLM model name (default: gpt-4o-mini)",
    )
    parser.add_argument(
        "--evaluator-llm-provider",
        type=str,
        default="anthropic",
        help="Evaluator LLM provider (default: anthropic)",
    )
    parser.add_argument(
        "--evaluator-llm-model",
        type=str,
        default="claude-haiku-4-5",
        help="Evaluator LLM model (default: claude-haiku-4-5)",
    )

    # vLLM options (Phase 7)
    parser.add_argument(
        "--vllm-endpoint",
        type=str,
        default=None,
        help="vLLM server endpoint URL (e.g., http://vllm.ml-models.svc.cluster.local:8000/v1)",
    )
    parser.add_argument(
        "--gpu-hourly-rate",
        type=float,
        default=0.98,
        help="GPU hourly rate for vLLM cost calculation (default: 0.98 for g6.xlarge L4)",
    )
    parser.add_argument(
        "--enable-faithfulness",
        action="store_true",
        default=False,
        help="Enable LLM-as-judge faithfulness metric (extra cost, slower)",
    )

    args = parser.parse_args()

    # Resolve paths
    index_dir = args.index
    if not index_dir.is_absolute():
        index_dir = PROJECT_ROOT / index_dir

    dataset_path = args.dataset
    if not dataset_path.is_absolute():
        dataset_path = PROJECT_ROOT / dataset_path

    # Derive collection name from index directory
    collection_name = index_dir.name
    logger.info(f"Collection: {collection_name}")

    # Create embedder
    from scripts.pipeline.run_embedding import make_embedder

    embedder = make_embedder(
        model_type=args.model_type,
        model_name=args.model,
    )

    # Create evaluator LLM
    if args.evaluator_llm_provider == "anthropic":
        from llama_index.llms.anthropic import Anthropic

        evaluator_llm = Anthropic(model=args.evaluator_llm_model)
    else:
        from llama_index.llms.openai import OpenAI

        evaluator_llm = OpenAI(model=args.evaluator_llm_model)

    result = run_synthesis_eval(
        index_dir=index_dir,
        collection_name=collection_name,
        embedder=embedder,
        dataset_path=dataset_path,
        k=args.k,
        output_dir=args.output,
        mlflow_experiment=args.mlflow,
        vectordb_type=args.vectordb_type,
        vectordb_host=args.vectordb_host,
        vectordb_port=args.vectordb_port,
        response_mode=args.response_mode,
        temperature=args.temperature,
        prompt_variant=args.prompt_variant,
        llm_provider=args.llm_provider,
        llm_model=args.llm_model,
        evaluator_llm=evaluator_llm,
        vllm_endpoint=args.vllm_endpoint,
        gpu_hourly_rate=args.gpu_hourly_rate,
        enable_faithfulness=args.enable_faithfulness,
    )

    # Print summary
    metrics = result["metrics"]
    print(f"\n{'='*60}")
    print("Synthesis Evaluation Results")
    print(f"  Mode:        {result['response_mode']}")
    print(f"  Temperature: {result['temperature']}")
    print(f"  Prompt:      {result['prompt_variant']}")
    print(f"  LLM:         {result['llm_provider']}/{result['llm_model']}")
    print(f"  Queries:     {result['total_queries']}")
    print(f"  Failed:      {metrics['failed_queries']}")
    print(f"\n  Keyword Coverage:   {metrics['avg_keyword_coverage']:.3f}")
    print(f"  Answer Relevance:   {metrics['avg_answer_relevance']:.3f}")
    print(f"  Hallucination:      {metrics['avg_hallucination_score']:.3f}")
    print(f"  Source Attribution:  {metrics['avg_source_attribution']:.3f}")
    print(f"  Avg Synthesis:      {metrics['avg_synthesis_ms']:.1f}ms")
    print(f"  Total Cost:         ${metrics['total_cost_usd']:.4f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
