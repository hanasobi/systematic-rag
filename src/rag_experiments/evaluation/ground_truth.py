"""Ground truth data structures for retrieval evaluation."""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Literal


@dataclass
class RetrievalExpectation:
    """Ground truth that works across chunking experiments.

    Uses multi-level validation (source OR keywords OR semantic) to survive
    chunking parameter changes.
    """

    query: str
    certification: str  # e.g., 'MLA-C01', 'SAA-C03'
    difficulty: str  # 'easy', 'medium', 'hard'

    # Query type for separate analysis
    query_type: Literal["question", "statement"] = "question"

    # Negative test support (validate filtering)
    is_negative_test: bool = False

    # Level 1: Source coverage (always works)
    expected_sources: List[str] = field(default_factory=list)
    min_source_coverage: float = 0.8  # 80% of sources must appear

    # Level 2: Keyword presence (chunking-resilient)
    must_contain_keywords: Optional[List[str]] = None
    keyword_match_threshold: float = 0.6  # 60% of keywords in top-k

    # Level 3: Semantic similarity (for critical tests)
    reference_chunk_text: Optional[str] = None
    min_similarity_to_reference: float = 0.85

    # For negative tests (similarity threshold)
    max_allowed_similarity: Optional[float] = None  # Default: 0.5

    # Level 4: Metadata validation
    expected_metadata: Optional[Dict[str, Any]] = None

    # Certification filter validation
    expected_certification_filter: Optional[str] = None

    # Latency expectations (for performance testing)
    max_retrieval_latency_ms: Optional[float] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RetrievalExpectation":
        """Create RetrievalExpectation from dictionary."""
        # Extract only fields that exist in the dataclass
        valid_fields = {
            k: v for k, v in data.items()
            if k in cls.__dataclass_fields__
        }
        return cls(**valid_fields)
