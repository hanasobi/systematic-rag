"""Performance metrics with component isolation."""

import time
from typing import Dict
import numpy as np


class PerformanceMetrics:
    """Measure performance with component isolation."""

    @staticmethod
    def measure_retrieval_latency(
        rag_engine,
        query: str,
        k: int = 10,
        filter_metadata: Dict = None,
        n_runs: int = 10
    ) -> Dict[str, float]:
        """Measure vectorstore latency in isolation.

        Critical: Multiple runs to get statistical distribution.
        This handles variance and gives more reliable comparisons.

        Args:
            rag_engine: RAG engine with retrieve() method
            query: Query string
            k: Number of chunks to retrieve
            filter_metadata: Optional metadata filters (e.g., {'certifications': 'SAA-C03'})
            n_runs: Number of runs for statistical distribution

        Returns:
            {
                'p50_ms': Median latency (use for comparison)
                'p95_ms': 95th percentile
                'mean_ms': Average
                'stddev_ms': Standard deviation (track variance)
                'min_ms': Minimum
                'max_ms': Maximum
            }
        """
        latencies = []

        for _ in range(n_runs):
            start = time.perf_counter()
            _ = rag_engine.retrieve(query, k=k, filter_metadata=filter_metadata)
            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies.append(elapsed_ms)

        return {
            'p50_ms': float(np.median(latencies)),  # Use this for comparisons
            'p95_ms': float(np.percentile(latencies, 95)),
            'mean_ms': float(np.mean(latencies)),
            'stddev_ms': float(np.std(latencies)),
            'min_ms': float(np.min(latencies)),
            'max_ms': float(np.max(latencies))
        }

    @staticmethod
    def compare_vectorstores(
        latency_a: Dict[str, float],
        latency_b: Dict[str, float],
        name_a: str = "A",
        name_b: str = "B"
    ) -> Dict:
        """Compare two vectorstore measurements statistically.

        Uses median (p50) for comparison, not mean.
        Reason: Median less affected by outliers.

        Args:
            latency_a: Latency metrics for experiment A
            latency_b: Latency metrics for experiment B
            name_a: Name of experiment A
            name_b: Name of experiment B

        Returns:
            {
                '{name_a}_p50_ms': Median latency for A
                '{name_b}_p50_ms': Median latency for B
                'improvement_pct': % improvement (positive = B is faster)
                'faster': Which experiment is faster
                'significant': Whether improvement > 5%
                'variance_a': Standard deviation for A
                'variance_b': Standard deviation for B
            }
        """
        p50_a = latency_a['p50_ms']
        p50_b = latency_b['p50_ms']

        improvement_pct = (p50_a - p50_b) / p50_a * 100

        return {
            f'{name_a}_p50_ms': p50_a,
            f'{name_b}_p50_ms': p50_b,
            'improvement_pct': improvement_pct,
            'faster': name_b if improvement_pct > 0 else name_a,
            'significant': abs(improvement_pct) > 5,  # >5% difference
            'variance_a': latency_a['stddev_ms'],
            'variance_b': latency_b['stddev_ms']
        }
