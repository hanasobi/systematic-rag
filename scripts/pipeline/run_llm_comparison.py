#!/usr/bin/env python3
"""LLM Comparison Report — Phase 7.

Reads synthesis eval result JSONs from a directory and generates a Markdown
comparison report with quality scores, latency percentiles, costs, and
winner recommendations.

Usage:
    python scripts/pipeline/run_llm_comparison.py \\
        --results-dir results/phase7 \\
        --output comparison_report.md
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Dict, Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Quality composite score weights
# ---------------------------------------------------------------------------
QUALITY_WEIGHTS = {
    "avg_answer_relevance": 0.35,
    "avg_keyword_coverage": 0.25,
    "avg_source_attribution": 0.20,
    "avg_hallucination_penalty": 0.10,  # 1 - hallucination_score
    "avg_faithfulness": 0.10,
}

# Without faithfulness, redistribute its weight
QUALITY_WEIGHTS_NO_FAITH = {
    "avg_answer_relevance": 0.40,
    "avg_keyword_coverage": 0.25,
    "avg_source_attribution": 0.20,
    "avg_hallucination_penalty": 0.15,
}


def load_result_files(results_dir: Path) -> List[Dict[str, Any]]:
    """Load all synthesis eval result JSONs from a directory.

    Args:
        results_dir: Directory containing result JSON files

    Returns:
        List of result dicts, one per model
    """
    results = []
    pattern = "synthesis__*_eval.json"

    for path in sorted(results_dir.glob(pattern)):
        try:
            with open(path) as f:
                data = json.load(f)
            results.append(data)
            logger.info(f"Loaded {path.name}")
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"Skipping {path.name}: {e}")

    return results


def _compute_quality_score(metrics: Dict[str, Any]) -> float:
    """Compute weighted quality composite score from metrics.

    Args:
        metrics: Aggregated metrics dict from eval results

    Returns:
        Quality score between 0.0 and 1.0
    """
    has_faith = "avg_faithfulness" in metrics
    weights = QUALITY_WEIGHTS if has_faith else QUALITY_WEIGHTS_NO_FAITH

    score = 0.0
    for key, weight in weights.items():
        if key == "avg_hallucination_penalty":
            val = 1.0 - metrics.get("avg_hallucination_score", 0.0)
        elif key == "avg_faithfulness":
            val = metrics.get("avg_faithfulness", 0.0)
        else:
            val = metrics.get(key, 0.0)
        score += val * weight

    return max(0.0, min(1.0, score))


def build_comparison_table(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build comparison table rows from loaded results.

    Args:
        results: List of result dicts from load_result_files()

    Returns:
        List of table row dicts with model info, metrics, quality score, cost efficiency
    """
    table = []

    for r in results:
        m = r.get("metrics", {})
        quality = _compute_quality_score(m)
        total_cost = m.get("total_cost_usd", 0.0)
        cost_eff = quality / total_cost if total_cost > 0 else float("inf")

        row = {
            "model": r.get("llm_model", "unknown"),
            "provider": r.get("llm_provider", "unknown"),
            "avg_keyword_coverage": m.get("avg_keyword_coverage", 0.0),
            "avg_answer_relevance": m.get("avg_answer_relevance", 0.0),
            "avg_hallucination_score": m.get("avg_hallucination_score", 0.0),
            "avg_source_attribution": m.get("avg_source_attribution", 0.0),
            "avg_synthesis_ms": m.get("avg_synthesis_ms", 0.0),
            "synthesis_p50_ms": m.get("synthesis_p50_ms", 0.0),
            "synthesis_p95_ms": m.get("synthesis_p95_ms", 0.0),
            "synthesis_p99_ms": m.get("synthesis_p99_ms", 0.0),
            "total_cost_usd": total_cost,
            "avg_cost_per_query": m.get("avg_cost_per_query", 0.0),
            "quality_score": quality,
            "cost_efficiency": cost_eff,
            "total_queries": m.get("total_queries", 0),
            "failed_queries": m.get("failed_queries", 0),
        }

        if "avg_faithfulness" in m:
            row["avg_faithfulness"] = m["avg_faithfulness"]

        table.append(row)

    return table


def rank_models(
    table: List[Dict[str, Any]], by: str = "quality"
) -> List[Dict[str, Any]]:
    """Rank models by the specified criterion.

    Args:
        table: Comparison table rows from build_comparison_table()
        by: Ranking criterion — 'quality', 'cost', or 'balanced'

    Returns:
        Sorted list of table rows
    """
    if by == "quality":
        return sorted(table, key=lambda r: r["quality_score"], reverse=True)
    elif by == "cost":
        return sorted(table, key=lambda r: r["total_cost_usd"])
    elif by == "balanced":
        # Balanced = quality_score * cost_efficiency (normalized)
        max_eff = max(
            (r["cost_efficiency"] for r in table if r["cost_efficiency"] != float("inf")),
            default=1.0,
        )
        max_eff = max(max_eff, 1e-9)

        def balanced_score(row):
            norm_eff = min(row["cost_efficiency"] / max_eff, 1.0)
            return row["quality_score"] * 0.6 + norm_eff * 0.4

        return sorted(table, key=balanced_score, reverse=True)
    else:
        raise ValueError(f"Unknown ranking criterion: {by}")


def generate_report(results: List[Dict[str, Any]]) -> str:
    """Generate a Markdown comparison report.

    Args:
        results: List of result dicts from load_result_files()

    Returns:
        Markdown-formatted report string
    """
    if not results:
        return "# LLM Comparison Report\n\nNo results found.\n"

    table = build_comparison_table(results)
    has_faith = any("avg_faithfulness" in row for row in table)

    lines = []
    lines.append("# Phase 7 — LLM Comparison Report\n")

    # Summary
    lines.append(f"**Models compared:** {len(table)}\n")

    # Quality ranking table
    lines.append("## Quality Ranking\n")
    quality_ranked = rank_models(table, by="quality")

    header = "| Rank | Model | Provider | Quality | Relevance | Keywords | Halluc. | Source Attr."
    sep = "|------|-------|----------|---------|-----------|----------|---------|-------------"
    if has_faith:
        header += " | Faithful."
        sep += "|----------"
    header += " |"
    sep += "|"

    lines.append(header)
    lines.append(sep)

    for i, row in enumerate(quality_ranked, 1):
        line = (
            f"| {i} | {row['model']} | {row['provider']} "
            f"| {row['quality_score']:.3f} "
            f"| {row['avg_answer_relevance']:.3f} "
            f"| {row['avg_keyword_coverage']:.3f} "
            f"| {row['avg_hallucination_score']:.3f} "
            f"| {row['avg_source_attribution']:.3f}"
        )
        if has_faith:
            line += f" | {row.get('avg_faithfulness', 'N/A')}"
        line += " |"
        lines.append(line)

    lines.append("")

    # Latency table
    lines.append("## Latency\n")
    lines.append("| Model | Avg (ms) | p50 (ms) | p95 (ms) | p99 (ms) |")
    lines.append("|-------|----------|----------|----------|----------|")
    for row in quality_ranked:
        lines.append(
            f"| {row['model']} "
            f"| {row['avg_synthesis_ms']:.0f} "
            f"| {row['synthesis_p50_ms']:.0f} "
            f"| {row['synthesis_p95_ms']:.0f} "
            f"| {row['synthesis_p99_ms']:.0f} |"
        )
    lines.append("")

    # Cost table
    lines.append("## Cost\n")
    cost_ranked = rank_models(table, by="cost")
    lines.append("| Rank | Model | Provider | Total Cost | Cost/Query | Cost Efficiency |")
    lines.append("|------|-------|----------|------------|------------|-----------------|")
    for i, row in enumerate(cost_ranked, 1):
        eff = f"{row['cost_efficiency']:.1f}" if row['cost_efficiency'] != float('inf') else "inf"
        lines.append(
            f"| {i} | {row['model']} | {row['provider']} "
            f"| ${row['total_cost_usd']:.4f} "
            f"| ${row['avg_cost_per_query']:.6f} "
            f"| {eff} |"
        )
    lines.append("")

    # Winners
    lines.append("## Recommendations\n")

    quality_winner = quality_ranked[0]
    cost_winner = cost_ranked[0]
    balanced_ranked = rank_models(table, by="balanced")
    balanced_winner = balanced_ranked[0]

    lines.append(
        f"- **Quality-First:** {quality_winner['model']} "
        f"(quality={quality_winner['quality_score']:.3f}, "
        f"cost=${quality_winner['total_cost_usd']:.4f})"
    )
    lines.append(
        f"- **Cost-First:** {cost_winner['model']} "
        f"(quality={cost_winner['quality_score']:.3f}, "
        f"cost=${cost_winner['total_cost_usd']:.4f})"
    )
    lines.append(
        f"- **Balanced:** {balanced_winner['model']} "
        f"(quality={balanced_winner['quality_score']:.3f}, "
        f"cost=${balanced_winner['total_cost_usd']:.4f})"
    )
    lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Generate LLM comparison report from Phase 7 eval results."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Directory containing synthesis eval JSON files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output file path for Markdown report (default: stdout)",
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    results = load_result_files(args.results_dir)
    if not results:
        logger.warning(f"No result files found in {args.results_dir}")
        sys.exit(1)

    report = generate_report(results)

    if args.output:
        args.output.write_text(report)
        logger.info(f"Report written to {args.output}")
    else:
        print(report)


if __name__ == "__main__":
    main()
