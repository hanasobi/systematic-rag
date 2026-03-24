"""
Decision logic for experiment winner selection.

Provides configurable decision profiles with weighted scoring
to determine the best experiment configuration.
"""

from typing import Dict, List, Tuple
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


# Decision Profiles
# Different use cases prioritize different metrics
PROFILES = {
    'rag-quality': {
        'name': 'RAG Quality Focus',
        'description': 'Prioritizes recall and precision for RAG applications',
        'weights': {
            'recall': 0.40,  # Coverage is critical - must retrieve relevant context
            'precision': 0.30,  # Relevance matters - avoid confusing the LLM
            'reliability': 0.20,  # Fewer failures = consistent results
            'ranking': 0.10  # NDCG/MRR less important (LLM can find answer anywhere)
        },
        'thresholds': {
            'min_recall': 0.60,           # Must retrieve at least 60% of relevant docs
            'max_failed_queries_pct': 0.15  # Max 15% failure rate
        }
    },
    'balanced': {
        'name': 'Balanced Performance',
        'description': 'Equal weighting across all dimensions',
        'weights': {
            'recall': 0.25,
            'precision': 0.25,
            'ranking': 0.25,
            'latency': 0.25
        },
        'thresholds': {}
    },
    'production-ready': {
        'name': 'Production Readiness',
        'description': 'Prioritizes speed and reliability over quality',
        'weights': {
            'latency': 0.50,  # Speed critical for user experience
            'reliability': 0.30,  # Must be consistent
            'quality': 0.20  # Good enough quality
        },
        'thresholds': {
            'max_p99_latency_ms': 500,
            'max_failed_queries_pct': 0.05
        }
    },
    'vectorstore-comparison': {
        'name': 'Vector Store Comparison',
        'description': 'Optimized for comparing vectorstore performance with similar quality',
        'weights': {
            'latency': 0.50,      # Primary differentiator between stores
            'quality': 0.30,      # Must maintain baseline quality
            'reliability': 0.20,  # Consistency matters
        },
        'thresholds': {
            'min_recall': 0.70,              # Don't sacrifice quality for speed
            'max_failed_queries_pct': 0.10,  # Maintain reliability
        }
    }
}


@dataclass
class ExperimentMetrics:
    """Aggregated metrics for an experiment."""
    experiment_id: str

    # Quality metrics (0-1 scale)
    avg_recall: float
    avg_precision: float
    avg_ndcg: float
    avg_mrr: float

    # Performance metrics
    avg_embedding_ms: float
    avg_search_ms: float
    avg_runtime_s: float

    # Reliability metrics
    total_queries: int
    failed_queries: int

    # Config info
    config: Dict

    # Optional metrics (with defaults)
    avg_reranking_ms: float = 0.0  # Default for non-reranking experiments

    @property
    def failed_queries_pct(self) -> float:
        """Calculate failure rate as percentage."""
        if self.total_queries == 0:
            return 0.0
        return self.failed_queries / self.total_queries

    @property
    def reliability_score(self) -> float:
        """Reliability as inverse of failure rate (0-1)."""
        return 1.0 - self.failed_queries_pct


def normalize_metrics(
    metrics: ExperimentMetrics,
    all_metrics: List[ExperimentMetrics]
) -> Dict[str, float]:
    """
    Normalize metrics to [0, 1] range for fair comparison.

    For quality metrics (higher is better), use direct normalization.
    For latency metrics (lower is better), use inverse normalization.
    """
    normalized = {}

    # Extract all values for each metric
    recalls = [m.avg_recall for m in all_metrics]
    precisions = [m.avg_precision for m in all_metrics]
    ndcgs = [m.avg_ndcg for m in all_metrics]
    mrrs = [m.avg_mrr for m in all_metrics]
    reliabilities = [m.reliability_score for m in all_metrics]
    latencies = [m.avg_search_ms for m in all_metrics]

    # Normalize quality metrics (higher is better)
    normalized['recall'] = normalize_higher_better(metrics.avg_recall, recalls)
    normalized['precision'] = normalize_higher_better(metrics.avg_precision, precisions)
    normalized['ranking'] = (
        normalize_higher_better(metrics.avg_ndcg, ndcgs) * 0.5 +
        normalize_higher_better(metrics.avg_mrr, mrrs) * 0.5
    )
    normalized['reliability'] = normalize_higher_better(metrics.reliability_score, reliabilities)

    # Normalize latency (lower is better)
    normalized['latency'] = normalize_lower_better(metrics.avg_search_ms, latencies)

    # Combined quality score for production-ready profile
    normalized['quality'] = (
        normalized['recall'] * 0.4 +
        normalized['precision'] * 0.3 +
        normalized['ranking'] * 0.3
    )

    return normalized


def normalize_higher_better(value: float, all_values: List[float]) -> float:
    """Normalize where higher values are better."""
    min_val = min(all_values)
    max_val = max(all_values)

    if max_val == min_val:
        return 1.0  # All equal

    return (value - min_val) / (max_val - min_val)


def normalize_lower_better(value: float, all_values: List[float]) -> float:
    """Normalize where lower values are better."""
    min_val = min(all_values)
    max_val = max(all_values)

    if max_val == min_val:
        return 1.0  # All equal

    # Invert: best (lowest) gets 1.0, worst (highest) gets 0.0
    return 1.0 - ((value - min_val) / (max_val - min_val))


def calculate_score(
    metrics: ExperimentMetrics,
    all_metrics: List[ExperimentMetrics],
    profile: str = 'rag-quality'
) -> float:
    """
    Calculate weighted score based on decision profile.

    Args:
        metrics: Metrics for the experiment to score
        all_metrics: Metrics for all experiments (for normalization)
        profile: Decision profile name

    Returns:
        Score between 0 and 1
    """
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile: {profile}. Available: {list(PROFILES.keys())}")

    profile_config = PROFILES[profile]
    weights = profile_config['weights']

    # Normalize metrics to [0, 1]
    normalized = normalize_metrics(metrics, all_metrics)

    # Calculate weighted score
    score = sum(
        normalized[metric] * weight
        for metric, weight in weights.items()
    )

    # Apply threshold penalties
    score = apply_thresholds(score, metrics, profile_config)

    return score


def apply_thresholds(
    score: float,
    metrics: ExperimentMetrics,
    profile_config: Dict
) -> float:
    """
    Apply threshold penalties to score.

    If experiment fails thresholds, reduce score significantly.
    """
    thresholds = profile_config.get('thresholds', {})

    # Check min recall threshold
    if 'min_recall' in thresholds:
        if metrics.avg_recall < thresholds['min_recall']:
            penalty = (thresholds['min_recall'] - metrics.avg_recall) * 2
            score *= max(0.5, 1.0 - penalty)  # Reduce score, minimum 50%
            logger.warning(
                f"{metrics.experiment_id}: Below min recall threshold "
                f"({metrics.avg_recall:.3f} < {thresholds['min_recall']})"
            )

    # Check max failure rate threshold
    if 'max_failed_queries_pct' in thresholds:
        if metrics.failed_queries_pct > thresholds['max_failed_queries_pct']:
            penalty = (metrics.failed_queries_pct - thresholds['max_failed_queries_pct']) * 3
            score *= max(0.3, 1.0 - penalty)  # Reduce score, minimum 30%
            logger.warning(
                f"{metrics.experiment_id}: Above max failure rate "
                f"({metrics.failed_queries_pct:.1%} > {thresholds['max_failed_queries_pct']:.1%})"
            )

    # Check max latency threshold
    if 'max_p99_latency_ms' in thresholds:
        # Approximate p99 as search_ms + 2*std (would need full data for real p99)
        # For now, use avg_search_ms as proxy
        if metrics.avg_search_ms > thresholds['max_p99_latency_ms']:
            penalty = (metrics.avg_search_ms - thresholds['max_p99_latency_ms']) / 1000
            score *= max(0.5, 1.0 - penalty)
            logger.warning(
                f"{metrics.experiment_id}: Above max latency threshold "
                f"({metrics.avg_search_ms:.0f}ms > {thresholds['max_p99_latency_ms']}ms)"
            )

    return score


def select_winner(
    experiments: List[ExperimentMetrics],
    profile: str = 'rag-quality'
) -> Tuple[ExperimentMetrics, float, Dict[str, float]]:
    """
    Select winning experiment based on profile.

    Args:
        experiments: List of experiment metrics
        profile: Decision profile name

    Returns:
        Tuple of (winner, winner_score, all_scores)
    """
    if not experiments:
        raise ValueError("No experiments provided")

    # Calculate scores for all experiments
    scores = {}
    for exp in experiments:
        scores[exp.experiment_id] = calculate_score(exp, experiments, profile)

    # Find winner (highest score)
    winner_id = max(scores, key=scores.get)
    winner = next(exp for exp in experiments if exp.experiment_id == winner_id)
    winner_score = scores[winner_id]

    logger.info(f"Winner: {winner_id} with score {winner_score:.4f}")

    # Calculate confidence (gap from 2nd place)
    sorted_scores = sorted(scores.values(), reverse=True)
    if len(sorted_scores) > 1:
        confidence = sorted_scores[0] - sorted_scores[1]
        logger.info(f"Confidence: {confidence:.4f} (gap from 2nd place)")

    return winner, winner_score, scores


def explain_decision(
    winner: ExperimentMetrics,
    all_experiments: List[ExperimentMetrics],
    profile: str = 'rag-quality'
) -> Dict[str, any]:
    """
    Generate explanation for why winner was selected.

    Returns detailed breakdown of scoring and rationale.
    """
    profile_config = PROFILES[profile]
    weights = profile_config['weights']

    # Get normalized metrics
    normalized = normalize_metrics(winner, all_experiments)

    # Break down score contribution
    contributions = {
        metric: normalized[metric] * weight
        for metric, weight in weights.items()
    }

    # Find advantages vs. other experiments
    advantages = []
    for metric in weights.keys():
        winner_val = normalized[metric]
        avg_val = sum(
            normalize_metrics(exp, all_experiments)[metric]
            for exp in all_experiments
        ) / len(all_experiments)

        if winner_val > avg_val + 0.05:  # 5% better
            diff_pct = (winner_val - avg_val) * 100
            advantages.append(f"+{diff_pct:.1f}% in {metric}")

    # Find acceptable tradeoffs
    tradeoffs = []
    for metric in weights.keys():
        winner_val = normalized[metric]
        max_val = max(
            normalize_metrics(exp, all_experiments)[metric]
            for exp in all_experiments
        )

        if winner_val < max_val - 0.05 and winner_val > 0.8:  # Slightly worse but still good
            diff_pct = (max_val - winner_val) * 100
            tradeoffs.append(f"-{diff_pct:.1f}% in {metric} (but still strong)")

    return {
        'profile': profile_config['name'],
        'score_breakdown': contributions,
        'advantages': advantages,
        'acceptable_tradeoffs': tradeoffs,
        'raw_metrics': {
            'recall': winner.avg_recall,
            'precision': winner.avg_precision,
            'ndcg': winner.avg_ndcg,
            'mrr': winner.avg_mrr,
            'failed_pct': winner.failed_queries_pct,
            'search_ms': winner.avg_search_ms
        }
    }
