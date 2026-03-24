#!/usr/bin/env python3
"""End-to-End Evaluation Report — Phase 8.

Reads all phase result JSONs, computes per-layer impact deltas, generates
a Markdown comparison report (naive vs optimized pipeline), and models
costs at different query volumes.

Usage:
    python scripts/pipeline/run_end_to_end_report.py \\
        --results-dir data/evaluation/results \\
        --phase7-dir data/evaluation/results/phase7 \\
        --output docs/PHASE8_END_TO_END.md
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

PROJECT_ROOT_PATH = str(Path(__file__).parent.parent.parent)
sys.path.insert(0, str(Path(PROJECT_ROOT_PATH) / "src"))
sys.path.insert(0, PROJECT_ROOT_PATH)

from scripts.pipeline.run_llm_comparison import (  # noqa: E402
    _compute_quality_score,
    load_result_files,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Retrieval result file names (relative to results_dir)
NAIVE_RETRIEVAL = "fixed_256_25__bge-base-en-v1.5_eval.json"
OPTIMIZED_RETRIEVAL = "recursive_1024_100__e5-large-v2_eval.json"
CHROMADB_RETRIEVAL = "recursive_1024_100__e5-large-v2__chromadb_eval.json"
QDRANT_RETRIEVAL = "recursive_1024_100__e5-large-v2__qdrant_eval.json"

# GPU hourly rates
GPU_RATES = {"L4 (g6.xlarge)": 0.98, "L40S (g6e.xlarge)": 1.86}

# Query volumes for cost comparison
COST_VOLUMES = [100, 1_000, 10_000, 100_000]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_retrieval_result(path: Path) -> Optional[Dict[str, Any]]:
    """Load a retrieval eval JSON file.

    Args:
        path: Path to the JSON file

    Returns:
        Parsed dict, or None if file is missing or invalid
    """
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"Cannot load {path}: {e}")
        return None


def load_synthesis_result(path: Path) -> Optional[Dict[str, Any]]:
    """Load a synthesis eval JSON file.

    Args:
        path: Path to the JSON file

    Returns:
        Parsed dict, or None if file is missing or invalid
    """
    return load_retrieval_result(path)  # Same JSON loading logic


# ---------------------------------------------------------------------------
# Deltas
# ---------------------------------------------------------------------------

def compute_retrieval_delta(
    before: Dict[str, Any],
    after: Dict[str, Any],
    k: int = 5,
) -> Dict[str, float]:
    """Compute retrieval metric deltas between two results.

    Args:
        before: Naive/baseline retrieval result
        after: Optimized retrieval result
        k: k value to compare (5, 10, or 20)

    Returns:
        Dict with precision_delta, recall_delta, mrr_delta, ndcg_delta
    """
    k_key = f"k_{k}"
    before_m = before.get("metrics", {}).get(k_key, {})
    after_m = after.get("metrics", {}).get(k_key, {})

    return {
        "precision_delta": after_m.get("avg_precision", 0) - before_m.get("avg_precision", 0),
        "recall_delta": after_m.get("avg_recall", 0) - before_m.get("avg_recall", 0),
        "mrr_delta": after_m.get("avg_mrr", 0) - before_m.get("avg_mrr", 0),
        "ndcg_delta": after_m.get("avg_ndcg", 0) - before_m.get("avg_ndcg", 0),
    }


def compute_synthesis_delta(
    naive: Dict[str, Any],
    optimized: Dict[str, Any],
) -> Dict[str, float]:
    """Compute synthesis quality deltas between naive and optimized.

    Args:
        naive: Naive pipeline synthesis result
        optimized: Optimized pipeline synthesis result

    Returns:
        Dict with quality_delta and individual metric deltas
    """
    naive_m = naive.get("metrics", {})
    opt_m = optimized.get("metrics", {})

    naive_quality = _compute_quality_score(naive_m)
    opt_quality = _compute_quality_score(opt_m)

    return {
        "quality_delta": opt_quality - naive_quality,
        "naive_quality": naive_quality,
        "optimized_quality": opt_quality,
        "keyword_coverage_delta": (
            opt_m.get("avg_keyword_coverage", 0)
            - naive_m.get("avg_keyword_coverage", 0)
        ),
        "answer_relevance_delta": (
            opt_m.get("avg_answer_relevance", 0)
            - naive_m.get("avg_answer_relevance", 0)
        ),
        "hallucination_delta": (
            opt_m.get("avg_hallucination_score", 0)
            - naive_m.get("avg_hallucination_score", 0)
        ),
        "source_attribution_delta": (
            opt_m.get("avg_source_attribution", 0)
            - naive_m.get("avg_source_attribution", 0)
        ),
    }


# ---------------------------------------------------------------------------
# Per-layer impact
# ---------------------------------------------------------------------------

# Layer comparison definitions: which files to compare
LAYER_DEFS = [
    {
        "layer": "Chunking + Embedding",
        "phases": "1+2",
        "before_file": NAIVE_RETRIEVAL,
        "after_file": OPTIMIZED_RETRIEVAL,
        "metric_type": "retrieval",
        "primary_metric": "mrr_delta",
    },
    {
        "layer": "VectorDB",
        "phases": "3",
        "before_file": CHROMADB_RETRIEVAL,
        "after_file": QDRANT_RETRIEVAL,
        "metric_type": "retrieval",
        "primary_metric": "ndcg_delta",
    },
]


def compute_per_layer_impact(
    results_dir: Path,
    k: int = 5,
) -> List[Dict[str, Any]]:
    """Compute per-layer impact ranking from existing result files.

    Args:
        results_dir: Directory containing result JSON files
        k: k value for retrieval comparisons

    Returns:
        List of layer impact dicts, sorted by primary_delta descending
    """
    impacts = []

    for layer_def in LAYER_DEFS:
        before_path = results_dir / layer_def["before_file"]
        after_path = results_dir / layer_def["after_file"]

        before = load_retrieval_result(before_path)
        after = load_retrieval_result(after_path)

        if before is None or after is None:
            logger.warning(
                f"Skipping {layer_def['layer']}: missing result files"
            )
            continue

        delta = compute_retrieval_delta(before, after, k=k)
        primary_delta = delta.get(layer_def["primary_metric"], 0.0)

        impacts.append({
            "layer": layer_def["layer"],
            "phases": layer_def["phases"],
            "primary_metric": layer_def["primary_metric"],
            "primary_delta": primary_delta,
            "deltas": delta,
        })

    # Sort by absolute primary delta, largest first
    impacts.sort(key=lambda x: abs(x["primary_delta"]), reverse=True)
    return impacts


# ---------------------------------------------------------------------------
# Cost modeling
# ---------------------------------------------------------------------------

def compute_cost_at_volume(
    cost_per_query: float,
    volume: int,
    gpu_hourly_rate: float = 0.0,
    avg_ms: float = 0.0,
) -> float:
    """Compute total cost at a given query volume.

    For API models: cost = cost_per_query * volume.
    For GPU models: cost = (avg_ms / 3_600_000) * gpu_hourly_rate * volume.

    Args:
        cost_per_query: API cost per query (0 for GPU models)
        volume: Number of queries
        gpu_hourly_rate: GPU instance cost per hour (0 for API models)
        avg_ms: Average synthesis latency in ms (for GPU cost calculation)

    Returns:
        Total cost in USD
    """
    if volume == 0:
        return 0.0

    if gpu_hourly_rate > 0 and avg_ms > 0:
        return (avg_ms / 3_600_000.0) * gpu_hourly_rate * volume
    return cost_per_query * volume


def build_cost_comparison(
    results: List[Dict[str, Any]],
    volumes: List[int],
) -> List[Dict[str, Any]]:
    """Build cost comparison table across models and volumes.

    Args:
        results: List of synthesis result dicts (Phase 7 format)
        volumes: List of query volumes to compute costs for

    Returns:
        List of row dicts with model name and cost_<volume> keys
    """
    table = []

    for r in results:
        m = r.get("metrics", {})
        provider = r.get("llm_provider", "unknown")
        model = r.get("llm_model", "unknown")
        cost_per_q = m.get("avg_cost_per_query", 0.0)
        avg_ms = m.get("avg_synthesis_ms", 0.0)

        # Determine GPU rate based on provider
        if provider == "vllm":
            gpu_rate = GPU_RATES.get("L4 (g6.xlarge)", 0.98)
        else:
            gpu_rate = 0.0

        row = {"model": model, "provider": provider}
        for v in volumes:
            row[f"cost_{v}"] = compute_cost_at_volume(
                cost_per_query=cost_per_q,
                volume=v,
                gpu_hourly_rate=gpu_rate,
                avg_ms=avg_ms,
            )
        table.append(row)

    return table


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def _fmt_delta(val: float, fmt: str = ".3f") -> str:
    """Format a delta value with sign prefix."""
    sign = "+" if val > 0 else ""
    return f"{sign}{val:{fmt}}"


def _fmt_pct(val: float) -> str:
    """Format a value as percentage change."""
    return f"{val * 100:+.1f}%"


def generate_report(
    results_dir: Path,
    phase7_dir: Optional[Path] = None,
    naive_synthesis_path: Optional[Path] = None,
) -> str:
    """Generate the Phase 8 End-to-End Evaluation report.

    Args:
        results_dir: Directory with all phase result JSONs
        phase7_dir: Directory with Phase 7 synthesis results
        naive_synthesis_path: Path to naive synthesis eval JSON

    Returns:
        Markdown-formatted report string
    """
    lines = []
    lines.append("# Phase 8 — End-to-End Evaluation\n")

    # --- Load data ---
    naive_ret = load_retrieval_result(results_dir / NAIVE_RETRIEVAL)
    opt_ret = load_retrieval_result(results_dir / OPTIMIZED_RETRIEVAL)

    naive_synth = None
    if naive_synthesis_path:
        naive_synth = load_synthesis_result(naive_synthesis_path)
    else:
        # Auto-discover naive synthesis in naive/ subdirectory
        naive_dir = results_dir / "naive"
        if naive_dir.exists():
            for p in sorted(naive_dir.glob("synthesis__*_eval.json")):
                naive_synth = load_synthesis_result(p)
                if naive_synth:
                    logger.info(f"Auto-discovered naive synthesis: {p.name}")
                    break

    # Load Phase 7 results
    phase7_results = []
    if phase7_dir and phase7_dir.exists():
        phase7_results = load_result_files(phase7_dir)

    # Find GPT-4o-mini from Phase 7 as optimized synthesis reference
    opt_synth = None
    for r in phase7_results:
        if r.get("llm_model") == "gpt-4o-mini":
            opt_synth = r
            break

    # --- Section 1: Pipeline-Vergleich ---
    lines.append("## Pipeline-Vergleich: Naive vs. Optimiert\n")

    lines.append("| Komponente | Naive Baseline | Optimierte Pipeline |")
    lines.append("|------------|----------------|---------------------|")
    lines.append("| Chunking | fixed_256_25 | recursive_1024_100 |")
    lines.append("| Embedding | bge-base-en-v1.5 (768d) | e5-large-v2 (1024d) |")
    lines.append("| VectorDB | ChromaDB | Qdrant |")
    lines.append("| Search | Dense | Dense |")
    lines.append("| Reranking | None | None |")
    lines.append("| Synthesis | tree_summarize / 0.0 | tree_summarize / 0.0 |")
    lines.append("| LLM | GPT-4o-mini | GPT-4o-mini |")
    lines.append("")

    # Retrieval comparison
    if naive_ret and opt_ret:
        lines.append("### Retrieval-Metriken (k=5)\n")
        delta = compute_retrieval_delta(naive_ret, opt_ret, k=5)
        naive_m = naive_ret["metrics"]["k_5"]
        opt_m = opt_ret["metrics"]["k_5"]

        lines.append(
            "| Metrik | Naive | Optimiert | Delta | Verbesserung |"
        )
        lines.append(
            "|--------|:-----:|:---------:|:-----:|:------------:|"
        )

        metrics = [
            ("Precision@5", "avg_precision", "precision_delta"),
            ("Recall@5", "avg_recall", "recall_delta"),
            ("MRR@5", "avg_mrr", "mrr_delta"),
            ("nDCG@5", "avg_ndcg", "ndcg_delta"),
        ]
        for label, key, delta_key in metrics:
            n_val = naive_m.get(key, 0)
            o_val = opt_m.get(key, 0)
            d_val = delta[delta_key]
            pct = d_val / n_val * 100 if n_val > 0 else 0
            lines.append(
                f"| {label} | {n_val:.3f} | {o_val:.3f} "
                f"| {_fmt_delta(d_val)} | {pct:+.1f}% |"
            )
        lines.append("")

    # Synthesis comparison
    if naive_synth and opt_synth:
        lines.append("### Synthesis-Metriken (GPT-4o-mini)\n")
        synth_delta = compute_synthesis_delta(naive_synth, opt_synth)
        naive_sm = naive_synth.get("metrics", {})
        opt_sm = opt_synth.get("metrics", {})

        lines.append(
            "| Metrik | Naive | Optimiert | Delta |"
        )
        lines.append(
            "|--------|:-----:|:---------:|:-----:|"
        )
        lines.append(
            f"| Quality Score | {synth_delta['naive_quality']:.3f} "
            f"| {synth_delta['optimized_quality']:.3f} "
            f"| {_fmt_delta(synth_delta['quality_delta'])} |"
        )
        synth_metrics = [
            ("Keyword Coverage", "avg_keyword_coverage", "keyword_coverage_delta"),
            ("Answer Relevance", "avg_answer_relevance", "answer_relevance_delta"),
            ("Hallucination Score", "avg_hallucination_score", "hallucination_delta"),
            ("Source Attribution", "avg_source_attribution", "source_attribution_delta"),
        ]
        for label, key, delta_key in synth_metrics:
            n_val = naive_sm.get(key, 0)
            o_val = opt_sm.get(key, 0)
            d_val = synth_delta[delta_key]
            lines.append(
                f"| {label} | {n_val:.3f} | {o_val:.3f} "
                f"| {_fmt_delta(d_val)} |"
            )
        lines.append("")
    elif not naive_synth:
        lines.append(
            "*Naive Synthesis-Ergebnis nicht vorhanden — "
            "nur Retrieval-Vergleich verfuegbar.*\n"
        )

    # --- Section 2: Per-Layer Impact ---
    lines.append("## Per-Layer Impact Ranking\n")
    impacts = compute_per_layer_impact(results_dir, k=5)

    if impacts:
        lines.append(
            "| Rang | Layer | Phase(n) | Primaere Metrik | Delta |"
        )
        lines.append(
            "|------|-------|----------|-----------------|:-----:|"
        )
        for i, imp in enumerate(impacts, 1):
            metric_label = imp["primary_metric"].replace("_delta", "").upper()
            lines.append(
                f"| {i} | {imp['layer']} | {imp['phases']} "
                f"| {metric_label} | {_fmt_delta(imp['primary_delta'])} |"
            )
        lines.append("")

        # Additional context for layers not in file comparisons
        lines.append("**Weitere Layer (qualitativ):**\n")
        lines.append(
            "- **Search Strategy (Phase 4):** Dense gewann — "
            "kein Qualitaetsgewinn durch Hybrid/BM25"
        )
        lines.append(
            "- **Reranking (Phase 5):** None gewann — "
            "kein Reranker verbesserte die Baseline signifikant"
        )
        lines.append(
            "- **Synthesis Mode (Phase 6):** tree_summarize/0.0/standard — "
            "einzige Config mit zuverlaessiger Negative-Test-Ablehnung (3/3)"
        )
        lines.append(
            "- **LLM Selection (Phase 7):** Qwen3-8B bester Quality Score "
            "(0.861 vs GPT-4o-mini 0.834, +3.2%)"
        )
        lines.append("")
    else:
        lines.append("*Keine Impact-Daten verfuegbar.*\n")

    # --- Section 3: Cost comparison ---
    if phase7_results:
        lines.append("## Kostenvergleich bei Scale\n")

        cost_table = build_cost_comparison(phase7_results, COST_VOLUMES)

        header = "| Modell | Provider"
        sep = "|--------|--------"
        for v in COST_VOLUMES:
            header += f" | {v:,}/Mo"
            sep += "|----------"
        header += " |"
        sep += "|"
        lines.append(header)
        lines.append(sep)

        for row in cost_table:
            line = f"| {row['model']} | {row['provider']}"
            for v in COST_VOLUMES:
                cost = row[f"cost_{v}"]
                if cost < 0.01:
                    line += f" | ${cost:.4f}"
                else:
                    line += f" | ${cost:.2f}"
            line += " |"
            lines.append(line)
        lines.append("")

    # --- Section 4: Empfehlungen ---
    lines.append("## Empfehlungen\n")

    lines.append(
        "- **Produktion (Safety-First):** "
        "GPT-4o-mini — beste Kosten-Qualitaets-Balance, "
        "zuverlaessige Negative-Test-Ablehnung"
    )
    lines.append(
        "- **Maximale Qualitaet:** "
        "Qwen3-8B (self-hosted auf L4) — "
        "bester Quality Score, kosteneffizient bei > 1k Queries/Monat"
    )
    lines.append(
        "- **Budget-Optimiert:** "
        "Gemma-3-27B-GPTQ (self-hosted auf L40S) — "
        "schnellstes Self-Hosted-Modell, gute Qualitaet"
    )
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate Phase 8 End-to-End Evaluation report."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Directory containing all phase result JSON files",
    )
    parser.add_argument(
        "--phase7-dir",
        type=Path,
        default=None,
        help="Directory containing Phase 7 synthesis results",
    )
    parser.add_argument(
        "--naive-synthesis",
        type=Path,
        default=None,
        help="Path to naive synthesis eval JSON",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output file path for Markdown report (default: stdout)",
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    report = generate_report(
        results_dir=args.results_dir,
        phase7_dir=args.phase7_dir,
        naive_synthesis_path=args.naive_synthesis,
    )

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report)
        logger.info(f"Report written to {args.output}")
    else:
        print(report)


if __name__ == "__main__":
    main()
