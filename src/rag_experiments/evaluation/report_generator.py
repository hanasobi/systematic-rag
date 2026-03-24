"""Generate analysis reports for experiment groups.

Produces markdown reports with:
- Experiment comparison tables
- Winner determination with rationale
- Detailed metric breakdowns
- Decision profile explanations
"""

from typing import List, Dict, Optional
from datetime import datetime
import logging

from .decision import ExperimentMetrics, select_winner, explain_decision, PROFILES

logger = logging.getLogger(__name__)


def generate_phase_comparison_report(
    experiments: List[ExperimentMetrics],
    profile: str = 'rag-quality',
    phase_name: str = "Phase Analysis",
    output_path: Optional[str] = None
) -> str:
    """Generate phase comparison report.

    Args:
        experiments: List of experiment metrics to compare
        profile: Decision profile name
        phase_name: Name of this analysis phase
        output_path: Optional path to save report

    Returns:
        Markdown report as string
    """
    if not experiments:
        raise ValueError("No experiments provided")

    # Select winner
    winner, winner_score, all_scores = select_winner(experiments, profile)
    explanation = explain_decision(winner, experiments, profile)

    # Build report sections
    sections = []

    # Header
    sections.append(f"# {phase_name} - Results Analysis\n")
    sections.append(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    sections.append(f"**Decision Profile**: {explanation['profile']}\n")
    sections.append("")

    # Experiments compared
    sections.append("## Experiments Compared\n")
    for exp in experiments:
        config_str = _format_config(exp.config)
        sections.append(f"- **{exp.experiment_id}**: {config_str}")
    sections.append("")

    # Summary table
    sections.append("## Summary Table\n")
    sections.append(_generate_summary_table(experiments, all_scores))
    sections.append("")

    # Detailed metrics
    sections.append("## Detailed Analysis\n")

    sections.append("### Quality Metrics\n")
    sections.append(_generate_quality_comparison(experiments))
    sections.append("")

    sections.append("### Performance Metrics\n")
    sections.append(_generate_performance_comparison(experiments))
    sections.append("")

    sections.append("### Reliability\n")
    sections.append(_generate_reliability_comparison(experiments))
    sections.append("")

    # Winner determination
    sections.append("## Winner Determination\n")
    sections.append(f"### Decision Profile: {explanation['profile']}\n")

    profile_config = PROFILES[profile]
    sections.append("**Weights**:")
    for metric, weight in profile_config['weights'].items():
        sections.append(f"- {metric}: {weight:.1%}")
    sections.append("")

    if 'thresholds' in profile_config and profile_config['thresholds']:
        sections.append("**Thresholds**:")
        for threshold, value in profile_config['thresholds'].items():
            sections.append(f"- {threshold}: {value}")
        sections.append("")

    sections.append(f"### Winner: {winner.experiment_id}\n")
    sections.append(f"**Score**: {winner_score:.4f}\n")

    sections.append("**Key Advantages**:")
    for advantage in explanation['advantages']:
        sections.append(f"- {advantage}")
    sections.append("")

    if explanation['acceptable_tradeoffs']:
        sections.append("**Acceptable Trade-offs**:")
        for tradeoff in explanation['acceptable_tradeoffs']:
            sections.append(f"- {tradeoff}")
        sections.append("")

    sections.append("**Raw Metrics**:")
    sections.append(f"- Recall: {explanation['raw_metrics']['recall']:.4f}")
    sections.append(f"- Precision: {explanation['raw_metrics']['precision']:.4f}")
    sections.append(f"- NDCG: {explanation['raw_metrics']['ndcg']:.4f}")
    sections.append(f"- MRR: {explanation['raw_metrics']['mrr']:.4f}")
    sections.append(f"- Failed queries: {explanation['raw_metrics']['failed_pct']:.2%}")
    sections.append(f"- Search latency: {explanation['raw_metrics']['search_ms']:.0f}ms")
    sections.append("")

    # Recommendation
    sections.append("## Recommendation\n")
    winner_config = _format_config(winner.config)
    sections.append(f"Use **{winner_config}** for subsequent experiments.\n")
    sections.append("")

    # Score breakdown for transparency
    sections.append("## Score Breakdown\n")
    sections.append("| Experiment | Score | Rank |")
    sections.append("|------------|-------|------|")

    sorted_exps = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
    for rank, (exp_id, score) in enumerate(sorted_exps, 1):
        marker = " (winner)" if rank == 1 else ""
        sections.append(f"| {exp_id} | {score:.4f} | {rank}{marker} |")
    sections.append("")

    # Compile report
    report = "\n".join(sections)

    # Save if path provided
    if output_path:
        with open(output_path, 'w') as f:
            f.write(report)
        logger.info(f"Report saved to {output_path}")

    return report


def _format_config(config: Dict) -> str:
    """Format config dict into readable string.

    Some loggers wrap config values in {'value': {...}} structure,
    so we need to unwrap them.
    """
    parts = []

    if 'embedder' in config:
        emb = config['embedder'].get('value', config['embedder'])
        parts.append(f"{emb.get('type', 'unknown')}/{emb.get('model', 'unknown')}")

    if 'chunking' in config:
        chunk = config['chunking'].get('value', config['chunking'])
        parts.append(f"chunk={chunk.get('chunk_size', '?')}/{chunk.get('overlap', '?')}")

    if 'retrieval' in config:
        retr = config['retrieval'].get('value', config['retrieval'])
        # Handle both k_values (list) and k (single value)
        if 'k_values' in retr:
            k_vals = retr['k_values']
            if isinstance(k_vals, list):
                if len(k_vals) == 1:
                    parts.append(f"k={k_vals[0]}")
                else:
                    parts.append(f"k={k_vals}")
            else:
                parts.append(f"k={k_vals}")
        elif 'k' in retr:
            parts.append(f"k={retr['k']}")

    return ", ".join(parts) if parts else "config not available"


def _generate_summary_table(experiments: List[ExperimentMetrics], scores: Dict[str, float]) -> str:
    """Generate summary comparison table."""
    lines = []
    lines.append(
        "| Experiment | Recall | Precision | NDCG | MRR "
        "| Failures | Search (ms) | Score |"
    )
    lines.append(
        "|------------|--------|-----------|------|-----"
        "|----------|-------------|-------|"
    )

    # Sort by score
    sorted_exps = sorted(experiments, key=lambda e: scores[e.experiment_id], reverse=True)

    for exp in sorted_exps:
        score = scores[exp.experiment_id]
        marker = " (winner)" if exp == sorted_exps[0] else ""

        lines.append(
            f"| {exp.experiment_id}{marker} | "
            f"{exp.avg_recall:.4f} | "
            f"{exp.avg_precision:.4f} | "
            f"{exp.avg_ndcg:.4f} | "
            f"{exp.avg_mrr:.4f} | "
            f"{exp.failed_queries}/{exp.total_queries} ({exp.failed_queries_pct:.1%}) | "
            f"{exp.avg_search_ms:.0f} | "
            f"{score:.4f} |"
        )

    return "\n".join(lines)


def _generate_quality_comparison(experiments: List[ExperimentMetrics]) -> str:
    """Generate quality metrics comparison."""
    lines = []

    # Find best values for highlighting
    best_recall = max(e.avg_recall for e in experiments)
    best_precision = max(e.avg_precision for e in experiments)
    best_ndcg = max(e.avg_ndcg for e in experiments)
    best_mrr = max(e.avg_mrr for e in experiments)

    lines.append("| Experiment | Recall@k | Precision@k | NDCG@k | MRR |")
    lines.append("|------------|----------|-------------|--------|-----|")

    for exp in experiments:
        recall_marker = " (best)" if exp.avg_recall == best_recall else ""
        precision_marker = " (best)" if exp.avg_precision == best_precision else ""
        ndcg_marker = " (best)" if exp.avg_ndcg == best_ndcg else ""
        mrr_marker = " (best)" if exp.avg_mrr == best_mrr else ""

        lines.append(
            f"| {exp.experiment_id} | "
            f"{exp.avg_recall:.4f}{recall_marker} | "
            f"{exp.avg_precision:.4f}{precision_marker} | "
            f"{exp.avg_ndcg:.4f}{ndcg_marker} | "
            f"{exp.avg_mrr:.4f}{mrr_marker} |"
        )

    return "\n".join(lines)


def _generate_performance_comparison(experiments: List[ExperimentMetrics]) -> str:
    """Generate performance metrics comparison."""
    lines = []

    # Check if any experiment has reranking
    has_reranking = any(e.avg_reranking_ms > 0 for e in experiments)

    # Lower is better for latency
    best_embedding = min(e.avg_embedding_ms for e in experiments)
    best_search = min(e.avg_search_ms for e in experiments)
    if has_reranking:
        best_reranking = min(e.avg_reranking_ms for e in experiments if e.avg_reranking_ms > 0)

    # Build header based on whether reranking is present
    if has_reranking:
        lines.append(
            "| Experiment | Embedding (ms) | Search (ms) "
            "| Reranking (ms) | Total Runtime (s) |"
        )
        lines.append(
            "|------------|----------------|-------------"
            "|----------------|-------------------|"
        )
    else:
        lines.append("| Experiment | Embedding (ms) | Search (ms) | Total Runtime (s) |")
        lines.append("|------------|----------------|-------------|-------------------|")

    for exp in experiments:
        embedding_marker = " (best)" if exp.avg_embedding_ms == best_embedding else ""
        search_marker = " (best)" if exp.avg_search_ms == best_search else ""

        if has_reranking:
            if exp.avg_reranking_ms > 0:
                reranking_marker = " (best)" if exp.avg_reranking_ms == best_reranking else ""
                reranking_val = f"{exp.avg_reranking_ms:.2f}{reranking_marker}"
            else:
                reranking_val = "N/A"

            lines.append(
                f"| {exp.experiment_id} | "
                f"{exp.avg_embedding_ms:.2f}{embedding_marker} | "
                f"{exp.avg_search_ms:.2f}{search_marker} | "
                f"{reranking_val} | "
                f"{exp.avg_runtime_s:.0f} |"
            )
        else:
            lines.append(
                f"| {exp.experiment_id} | "
                f"{exp.avg_embedding_ms:.2f}{embedding_marker} | "
                f"{exp.avg_search_ms:.2f}{search_marker} | "
                f"{exp.avg_runtime_s:.0f} |"
            )

    return "\n".join(lines)


def _generate_reliability_comparison(experiments: List[ExperimentMetrics]) -> str:
    """Generate reliability metrics comparison."""
    lines = []

    # Lower failure rate is better
    best_reliability = max(e.reliability_score for e in experiments)

    lines.append("| Experiment | Total Queries | Failed | Failure Rate | Reliability Score |")
    lines.append("|------------|---------------|--------|--------------|-------------------|")

    for exp in experiments:
        reliability_marker = " (best)" if exp.reliability_score == best_reliability else ""

        lines.append(
            f"| {exp.experiment_id} | "
            f"{exp.total_queries} | "
            f"{exp.failed_queries} | "
            f"{exp.failed_queries_pct:.2%} | "
            f"{exp.reliability_score:.4f}{reliability_marker} |"
        )

    return "\n".join(lines)
