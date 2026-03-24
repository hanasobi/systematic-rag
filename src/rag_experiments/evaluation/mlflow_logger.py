"""MLflow experiment tracking logger.

Drop-in replacement for WandBLogger. Tracks experiments against
a configured MLflow tracking server (self-hosted or local).

Configuration priority for tracking URI:
    1. MLFLOW_TRACKING_URI environment variable
    2. tracking_uri parameter passed to init_experiment()
    3. Default: local ./mlruns directory
"""
import logging
import os
from typing import Dict, Any, Optional, List

try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    HAS_MLFLOW = False

logger = logging.getLogger(__name__)


def _flatten_dict(
    d: Dict[str, Any], parent_key: str = "", sep: str = "."
) -> Dict[str, Any]:
    """Flatten a nested dict using dot notation.

    MLflow log_params() does not accept nested dicts,
    so we flatten: {'vectorstore': {'type': 'qdrant'}}
    becomes: {'vectorstore.type': 'qdrant'}
    """
    items: list = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, new_key, sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


class MLflowLogger:
    """MLflow experiment tracking logger.

    Interface matches WandBLogger for compatibility with experiment runners.
    Tracks against a configured MLflow server (env var, parameter, or local).

    Usage::

        logger = MLflowLogger()
        logger.init_experiment(
            "exp_001_k10",
            config={"vectorstore": {"type": "qdrant"}, "k": 10},
            project="rag-experiments",
            tags=["baseline", "chunking"],
            group="phase2"
        )
        logger.log_experiment_summary("exp_001_k10", {
            "avg_precision": 0.85,
            "avg_recall": 0.90,
        })
        logger.finish()
    """

    def __init__(self):
        self.run = None
        self._experiment_id = None

    def init_experiment(
        self,
        exp_id: str,
        config: Dict[str, Any],
        project: str = "rag-experiments",
        tags: Optional[List[str]] = None,
        group: Optional[str] = None,
        tracking_uri: Optional[str] = None,
    ):
        """Initialize an MLflow experiment run.

        Args:
            exp_id: Experiment ID (used as MLflow run name)
            config: Configuration dict to log as parameters
            project: MLflow experiment name (maps from W&B project)
            tags: Optional list of tags for this run
            group: Optional group name for organizing related runs
            tracking_uri: Optional MLflow tracking URI (env var overrides)
        """
        if not HAS_MLFLOW:
            logger.warning(
                "mlflow not installed. Install with: pip install mlflow"
            )
            self._experiment_id = exp_id
            return

        self._experiment_id = exp_id

        # Set tracking URI: env var > parameter > default (local)
        uri = os.getenv("MLFLOW_TRACKING_URI") or tracking_uri
        if uri:
            mlflow.set_tracking_uri(uri)
            logger.info(f"MLflow tracking URI: {uri}")

        # Set experiment (creates if not exists)
        mlflow.set_experiment(project)

        # Build tags dict
        run_tags = {}

        # Add list tags as indexed keys
        all_tags = list(tags or [])

        # Merge tags from MLFLOW_TAGS env var (set by Argo workflow)
        env_tags = os.getenv("MLFLOW_TAGS", "").strip()
        if env_tags:
            all_tags.extend(env_tags.split(","))

        # Add vectorstore type tag from config
        vectorstore_type = config.get("vectorstore", {}).get("type")
        if vectorstore_type:
            all_tags.append(vectorstore_type)

        for i, tag in enumerate(all_tags):
            run_tags[f"tag_{i}"] = tag.strip()

        if group:
            run_tags["group"] = group

        # Start run
        try:
            self.run = mlflow.start_run(run_name=exp_id, tags=run_tags)

            # Log config as parameters (flattened)
            flat_config = _flatten_dict(config)
            # MLflow params must be strings and max 500 chars
            safe_params = {}
            for k, v in flat_config.items():
                str_val = str(v)
                if len(str_val) > 500:
                    str_val = str_val[:497] + "..."
                safe_params[k] = str_val

            if safe_params:
                mlflow.log_params(safe_params)

            logger.info(
                f"MLflow run started: {exp_id} "
                f"(experiment={project})"
            )
        except Exception as e:
            logger.error(f"Failed to start MLflow run: {e}")
            self.run = None

    def log_query_result(self, result: Any):
        """Log a single query result (disabled for storage efficiency)."""
        pass

    def log_experiment_summary(
        self, exp_id: str, metrics: Dict[str, Any]
    ):
        """Log aggregated experiment metrics.

        Maps metric keys to consistent names (same mapping as WandBLogger)
        and logs them to the active MLflow run.

        Args:
            exp_id: Experiment identifier
            metrics: Dictionary of aggregated metrics
        """
        if not HAS_MLFLOW or self.run is None:
            logger.info(
                f"MLflow run not active, skipping metrics for {exp_id}"
            )
            return

        log_dict: Dict[str, float] = {}

        # Retrieval metrics
        if "avg_precision" in metrics:
            log_dict["precision_at_k"] = metrics["avg_precision"]
        if "avg_recall" in metrics:
            log_dict["recall_at_k"] = metrics["avg_recall"]
        if "avg_mrr" in metrics:
            log_dict["mrr"] = metrics["avg_mrr"]
        if "avg_ndcg" in metrics:
            log_dict["ndcg_at_k"] = metrics["avg_ndcg"]

        # Synthesis LLM metrics
        if "avg_faithfulness" in metrics:
            log_dict["faithfulness"] = metrics["avg_faithfulness"]
        if "avg_answer_relevance" in metrics:
            log_dict["answer_relevance"] = metrics[
                "avg_answer_relevance"
            ]
        if "avg_answer_quality" in metrics:
            log_dict["answer_quality"] = metrics["avg_answer_quality"]
        if "avg_conciseness" in metrics:
            log_dict["conciseness"] = metrics["avg_conciseness"]
        if "avg_source_attribution" in metrics:
            log_dict["source_attribution"] = metrics[
                "avg_source_attribution"
            ]
        if "avg_hallucination_score" in metrics:
            log_dict["hallucination_score"] = metrics[
                "avg_hallucination_score"
            ]

        # Timing metrics
        log_dict["embedding_ms"] = metrics.get("avg_embedding_ms", 0)
        log_dict["search_ms"] = metrics.get("avg_search_ms", 0)
        log_dict["reranking_ms"] = metrics.get(
            "rerank_latency_mean_ms",
            metrics.get("avg_reranking_ms", 0),
        )
        log_dict["synthesis_ms"] = metrics.get("avg_synthesis_ms", 0)
        if "synthesis_p50_ms" in metrics:
            log_dict["synthesis_p50_ms"] = metrics["synthesis_p50_ms"]
        if "synthesis_p95_ms" in metrics:
            log_dict["synthesis_p95_ms"] = metrics["synthesis_p95_ms"]
        if "synthesis_p99_ms" in metrics:
            log_dict["synthesis_p99_ms"] = metrics["synthesis_p99_ms"]
        log_dict["total_ms"] = metrics.get(
            "total_latency_mean_ms",
            metrics.get("avg_total_ms", 0),
        )

        # Cost metrics (synthesis experiments)
        if "total_tokens" in metrics:
            log_dict["total_tokens"] = float(metrics["total_tokens"])
        if "total_cost_usd" in metrics:
            log_dict["total_cost_usd"] = metrics["total_cost_usd"]
        if "avg_cost_per_query" in metrics:
            log_dict["avg_cost_per_query"] = metrics[
                "avg_cost_per_query"
            ]

        # Query counts
        if "total_queries" in metrics:
            log_dict["total_queries"] = float(metrics["total_queries"])
        if "failed_queries" in metrics:
            log_dict["failed_queries"] = float(
                metrics["failed_queries"]
            )

        try:
            mlflow.log_metrics(log_dict)
            logger.info(
                f"Logged {len(log_dict)} metrics for {exp_id}"
            )
        except Exception as e:
            logger.error(f"Failed to log metrics: {e}")

    def finish(self):
        """End the current MLflow run."""
        if HAS_MLFLOW and self.run is not None:
            try:
                mlflow.end_run()
                logger.info(
                    f"MLflow run ended: {self._experiment_id}"
                )
            except Exception as e:
                logger.error(f"Failed to end MLflow run: {e}")
        self.run = None
        self._experiment_id = None
