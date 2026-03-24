"""Configuration management for RAG Experiments system."""

from pathlib import Path
from typing import Optional, List
from pydantic import BaseModel, Field, field_validator, model_validator, ValidationError
import yaml
import logging
from logging.handlers import RotatingFileHandler
import os

from .defaults import (
    # Chunking
    DEFAULT_CHUNKING_STRATEGY,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHUNK_OVERLAP,
    # Embeddings
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EMBEDDING_DIMENSION,
    DEFAULT_CACHE_ENABLED,
    DEFAULT_CACHE_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_CACHE_SIZE_MB,
    DEFAULT_BATCH_DELAY_SECONDS,
    # VectorDB
    DEFAULT_VECTORDB_TYPE,
    DEFAULT_VECTORDB_PATH,
    DEFAULT_VECTORDB_COLLECTION,
    # Reranking
    DEFAULT_RERANK_STRATEGY,
    DEFAULT_RERANK_TOP_N,
    DEFAULT_SENTENCE_TRANSFORMER_MODEL,
    DEFAULT_SIMILARITY_CUTOFF,
    # Synthesis
    DEFAULT_LLM_PROVIDER,
    DEFAULT_LLM_MODEL,
    DEFAULT_RESPONSE_MODE,
    # Storage
    DEFAULT_RAW_DOCS_PATH,
    DEFAULT_PROCESSED_DOCS_PATH,
    DEFAULT_S3_BUCKET
)

# Setup logging for configuration validation errors
logger = logging.getLogger(__name__)


def _setup_config_logging() -> None:
    """Setup rotating file handler for config validation errors."""
    log_dir = Path('logs')
    log_dir.mkdir(exist_ok=True)

    handler = RotatingFileHandler(
        log_dir / 'rag_operations.log',
        maxBytes=10_000_000,  # 10MB
        backupCount=3,
        encoding='utf-8'
    )

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    handler.setFormatter(formatter)

    # Get log level from environment (default: INFO)
    log_level_name = os.getenv('LOG_LEVEL', 'INFO').upper()
    log_level = getattr(logging, log_level_name, logging.INFO)

    if not any(isinstance(h, RotatingFileHandler) for h in logger.handlers):
        logger.addHandler(handler)
        logger.setLevel(log_level)


# Setup logging when module loads
_setup_config_logging()


class VectorDBConfig(BaseModel):
    """Configuration for vector database."""

    type: str = Field(default=DEFAULT_VECTORDB_TYPE, description="Vector database type")
    path: Optional[str] = Field(
        default=DEFAULT_VECTORDB_PATH,
        description="Database storage path (for embedded mode)"
    )
    host: Optional[str] = Field(
        default=None,
        description="Database server hostname (for server mode)"
    )
    port: Optional[int] = Field(default=6333, description="Database server port (for server mode)")
    collection: str = Field(
        default=DEFAULT_VECTORDB_COLLECTION, description="Collection name for documents"
    )

    @field_validator('type')
    @classmethod
    def validate_type(cls, v: str) -> str:
        """Validate vector database type is supported."""
        allowed = {'chromadb', 'qdrant', 'weaviate'}
        if v not in allowed:
            raise ValueError(
                f"type must be one of {allowed}, got: '{v}'. "
                f"Currently ChromaDB, Qdrant, and Weaviate are supported."
            )
        return v


class ChunkingConfig(BaseModel):
    """Configuration for text chunking strategy."""

    strategy: str = Field(
        default=DEFAULT_CHUNKING_STRATEGY, description="Chunking strategy to use"
    )
    chunk_size: int = Field(
        default=DEFAULT_CHUNK_SIZE, description="Size of each chunk in characters"
    )
    overlap: int = Field(
        default=DEFAULT_CHUNK_OVERLAP, description="Overlap between chunks"
    )

    @field_validator('strategy')
    @classmethod
    def validate_strategy(cls, v: str) -> str:
        """Validate chunking strategy is supported."""
        allowed = {'fixed', 'recursive'}
        if v not in allowed:
            raise ValueError(
                f"strategy must be one of {allowed}, got: '{v}'. "
                f"Use 'recursive' for semantic-aware chunking (recommended) "
                f"or 'fixed' for simple character-based chunking."
            )
        return v

    @field_validator('chunk_size')
    @classmethod
    def validate_chunk_size(cls, v: int) -> int:
        """Validate chunk size is positive."""
        if v <= 0:
            raise ValueError(
                f"chunk_size must be > 0, got: {v}. "
                f"Recommended: 512 characters (~128 tokens)."
            )
        return v

    @field_validator('overlap')
    @classmethod
    def validate_overlap(cls, v: int) -> int:
        """Validate overlap is non-negative."""
        if v < 0:
            raise ValueError(
                f"overlap must be >= 0, got: {v}. "
                f"Typical: 50 characters (~10% of chunk_size)."
            )
        return v

    @model_validator(mode='after')
    def validate_overlap_less_than_chunk_size(self):
        """Validate overlap is less than chunk size."""
        if self.overlap >= self.chunk_size:
            raise ValueError(
                f"overlap ({self.overlap}) must be < chunk_size ({self.chunk_size}). "
                f"Typical ratio: ~10% (e.g., 50/512)."
            )
        return self


class EmbeddingConfig(BaseModel):
    """Configuration for embeddings generation."""

    type: str = Field(
        default="bge", description="Embedder type: 'bge' or 'e5'"
    )
    model: str = Field(
        default=DEFAULT_EMBEDDING_MODEL, description="Embedding model name"
    )
    dimension: int = Field(
        default=DEFAULT_EMBEDDING_DIMENSION, description="Embedding dimension size"
    )
    cache_enabled: bool = Field(
        default=DEFAULT_CACHE_ENABLED, description="Enable embedding cache"
    )
    cache_path: str = Field(
        default=DEFAULT_CACHE_DIR, description="Cache directory path"
    )
    batch_size: int = Field(
        default=DEFAULT_BATCH_SIZE,
        description="Batch size for embedding generation (prevents GPU memory overflow)"
    )
    max_cache_size_mb: int = Field(
        default=DEFAULT_MAX_CACHE_SIZE_MB,
        description="Maximum cache size in MB (0 = unlimited). Evicts least recently used."
    )
    batch_delay_seconds: Optional[float] = Field(
        default=DEFAULT_BATCH_DELAY_SECONDS,
        description=(
            "Delay between embedding batches in seconds. "
            "None = auto-detect (0.1 for MPS, 0.0 for CUDA/CPU), "
            "0.0 = no delay, 0.1 = typical for MPS to prevent memory fragmentation"
        )
    )

    @field_validator('dimension')
    @classmethod
    def validate_dimension(cls, v: int) -> int:
        """Validate embedding dimension is positive."""
        if v <= 0:
            raise ValueError(
                f"dimension must be > 0, got: {v}. "
                f"Common values: 384 (bge-small), 768 (bge-base), 1024 (bge-large)."
            )
        return v

    @field_validator('batch_size')
    @classmethod
    def validate_batch_size(cls, v: int) -> int:
        """Validate batch size is positive."""
        if v <= 0:
            raise ValueError(
                f"batch_size must be > 0, got: {v}. "
                f"Recommended: 25 (6GB GPU), 50 (12GB GPU), 200 (24GB GPU)."
            )
        return v

    @field_validator('max_cache_size_mb')
    @classmethod
    def validate_max_cache_size(cls, v: int) -> int:
        """Validate cache size is non-negative."""
        if v < 0:
            raise ValueError(
                f"max_cache_size_mb must be >= 0, got: {v}. "
                f"Use 0 for unlimited, 500 for production (prevents unbounded growth)."
            )
        return v

    @field_validator('batch_delay_seconds')
    @classmethod
    def validate_batch_delay(cls, v: Optional[float]) -> Optional[float]:
        """Validate batch delay is non-negative if specified."""
        if v is not None and v < 0:
            raise ValueError(
                f"batch_delay_seconds must be >= 0, got: {v}. "
                f"Use None for auto-detect (0.1 for MPS, 0.0 for CUDA/CPU)."
            )
        return v


class StorageConfig(BaseModel):
    """Configuration for data storage."""

    raw_docs: str = Field(default=DEFAULT_RAW_DOCS_PATH, description="Raw documents directory")
    processed_docs: str = Field(
        default=DEFAULT_PROCESSED_DOCS_PATH, description="Processed documents directory"
    )
    s3_bucket: str = Field(
        default=DEFAULT_S3_BUCKET, description="S3 bucket for backups"
    )


class RerankingConfig(BaseModel):
    """Configuration for chunk re-ranking with Strategy pattern."""

    enabled: bool = Field(
        default=False,
        description="Enable reranking (disabled by default for performance)"
    )
    strategy: str = Field(
        default=DEFAULT_RERANK_STRATEGY,
        description=(
            "Reranking strategy: 'sentence_transformer' (recommended), "
            "'similarity', or 'llm'"
        )
    )
    top_n: int = Field(
        default=DEFAULT_RERANK_TOP_N,
        description="Number of top chunks to keep after re-ranking"
    )

    # Strategy-specific settings
    sentence_transformer_model: str = Field(
        default=DEFAULT_SENTENCE_TRANSFORMER_MODEL,
        description="Cross-encoder model for SentenceTransformerReranker"
    )
    similarity_cutoff: float = Field(
        default=DEFAULT_SIMILARITY_CUTOFF,
        description="Minimum similarity score for SimilarityReranker (0-1)"
    )

    @field_validator('strategy')
    @classmethod
    def validate_strategy(cls, v: str) -> str:
        """Validate reranking strategy is supported."""
        allowed = {'sentence_transformer', 'similarity', 'llm'}
        if v not in allowed:
            raise ValueError(
                f"strategy must be one of {allowed}, got: '{v}'. "
                f"Recommended: 'sentence_transformer' for best quality/cost balance."
            )
        return v

    @field_validator('top_n')
    @classmethod
    def validate_top_n(cls, v: int) -> int:
        """Validate top_n is positive."""
        if v <= 0:
            raise ValueError(
                f"top_n must be > 0, got: {v}. "
                f"Typical: 5 chunks (balances context vs relevance)."
            )
        return v

    @field_validator('similarity_cutoff')
    @classmethod
    def validate_similarity_cutoff(cls, v: float) -> float:
        """Validate similarity cutoff is between 0 and 1."""
        if not 0 <= v <= 1:
            raise ValueError(
                f"similarity_cutoff must be between 0 and 1, got: {v}. "
                f"Typical: 0.7 (reasonable threshold for relevance)."
            )
        return v


class SynthesisConfig(BaseModel):
    """Configuration for LlamaIndex response synthesis.

    Note: This config is used when instantiating HybridRAGEngine.
    To enable/disable synthesis, choose between:
    - RAGEngine: No synthesis, returns raw chunks
    - HybridRAGEngine: Synthesis enabled, returns natural language responses
    """

    llm_provider: str = Field(
        default=DEFAULT_LLM_PROVIDER,
        description="LLM provider for synthesis ('openai' or 'anthropic')"
    )
    model_name: str = Field(
        default=DEFAULT_LLM_MODEL,
        description="Model name for synthesis (e.g., 'gpt-4o-mini', 'claude-3-haiku-20240307')"
    )
    response_mode: str = Field(
        default=DEFAULT_RESPONSE_MODE,
        description="Response synthesis mode (tree_summarize, refine, compact, simple_summarize)"
    )
    reranking: RerankingConfig = Field(
        default_factory=RerankingConfig,
        description="Re-ranking configuration"
    )

    @field_validator('llm_provider')
    @classmethod
    def validate_llm_provider(cls, v: str) -> str:
        """Validate LLM provider is supported."""
        allowed = {'openai', 'anthropic'}
        if v not in allowed:
            raise ValueError(
                f"llm_provider must be one of {allowed}, got: '{v}'. "
                f"OpenAI: gpt-4o-mini (fast, cheap), Anthropic: claude-3-haiku-20240307."
            )
        return v

    @field_validator('response_mode')
    @classmethod
    def validate_response_mode(cls, v: str) -> str:
        """Validate response mode is supported by LlamaIndex."""
        allowed = {'tree_summarize', 'refine', 'compact', 'simple_summarize'}
        if v not in allowed:
            raise ValueError(
                f"response_mode must be one of {allowed}, got: '{v}'. "
                f"Recommended: 'tree_summarize' for best quality (hierarchical synthesis)."
            )
        return v


class MLflowConfig(BaseModel):
    """Configuration for MLflow experiment tracking.

    Tracking URI resolution order:
        1. MLFLOW_TRACKING_URI environment variable (highest priority)
        2. tracking_uri from this config
        3. Default: local ./mlruns directory
    """

    tracking_uri: Optional[str] = Field(
        default=None,
        description=(
            "MLflow tracking server URI. "
            "Overridden by MLFLOW_TRACKING_URI env var."
        ),
    )
    experiment_name: str = Field(
        default="rag-experiments",
        description="Default MLflow experiment name",
    )
    tags: List[str] = Field(
        default_factory=list,
        description="Default tags applied to all runs",
    )


class RAGConfig(BaseModel):
    """Main configuration for RAG system."""

    vector_db: VectorDBConfig = Field(
        default_factory=VectorDBConfig, description="Vector database configuration"
    )
    chunking: ChunkingConfig = Field(
        default_factory=ChunkingConfig, description="Chunking configuration"
    )
    embeddings: EmbeddingConfig = Field(
        default_factory=EmbeddingConfig, description="Embeddings configuration"
    )
    storage: StorageConfig = Field(
        default_factory=StorageConfig, description="Storage configuration"
    )
    synthesis: SynthesisConfig = Field(
        default_factory=SynthesisConfig, description="Response synthesis configuration"
    )
    mlflow: MLflowConfig = Field(
        default_factory=MLflowConfig, description="MLflow tracking configuration"
    )

    @classmethod
    def from_yaml(cls, path: str) -> "RAGConfig":
        """Load configuration from YAML file with error logging.

        Args:
            path: Path to YAML configuration file

        Returns:
            RAGConfig instance with loaded configuration

        Raises:
            FileNotFoundError: If configuration file doesn't exist
            yaml.YAMLError: If YAML is invalid
            ValidationError: If configuration values are invalid
        """
        config_path = Path(path)

        try:
            if not config_path.exists():
                logger.error(f"✗ Configuration file not found: {path}")
                raise FileNotFoundError(f"Configuration file not found: {path}")

            logger.info(f"Loading configuration from {path}")

            with open(config_path) as f:
                data = yaml.safe_load(f)

            config = cls(**data)
            logger.info(f"✓ Configuration loaded successfully from {path}")
            return config

        except ValidationError as e:
            logger.error(
                f"✗ Configuration validation failed for {path}:\n{e}",
                exc_info=False
            )
            raise
        except yaml.YAMLError as e:
            logger.error(f"✗ Invalid YAML in {path}: {e}", exc_info=False)
            raise

    @classmethod
    def load(cls, path: Optional[str] = None) -> "RAGConfig":
        """Smart loader: Auto-detect local file vs Kubernetes ConfigMap.

        Args:
            path: Optional path to configuration file. If None, uses smart detection.

        Returns:
            RAGConfig instance with loaded configuration
        """
        if path:
            logger.info(f"Using explicit config path: {path}")
            return cls.from_yaml(path)

        # Try local development path first
        local_path = Path("config/rag_config.yaml")
        if local_path.exists():
            logger.info(f"Using local development config: {local_path}")
            return cls.from_yaml(str(local_path))

        # Try Kubernetes ConfigMap mount path
        k8s_path = Path("/app/config/rag_config.yaml")
        if k8s_path.exists():
            logger.info(f"Using Kubernetes ConfigMap config: {k8s_path}")
            return cls.from_yaml(str(k8s_path))

        error_msg = (
            "Configuration file not found in any location. "
            "Searched:\n"
            f"  - Local: {local_path.absolute()}\n"
            f"  - Kubernetes: {k8s_path}\n"
            "Please ensure config/rag_config.yaml exists (local) or "
            "ConfigMap is mounted at /app/config/ (Kubernetes)."
        )
        logger.error(f"✗ {error_msg}")
        raise FileNotFoundError(error_msg)

    def to_yaml(self, path: str) -> None:
        """Save configuration to YAML file.

        Args:
            path: Path where to save the configuration
        """
        config_path = Path(path)
        config_path.parent.mkdir(parents=True, exist_ok=True)

        with open(config_path, "w") as f:
            yaml.dump(self.model_dump(), f, default_flow_style=False, sort_keys=False)
