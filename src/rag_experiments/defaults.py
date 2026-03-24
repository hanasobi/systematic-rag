"""Default configuration values for RAG Experiments system.

SINGLE SOURCE OF TRUTH
======================
This module is the canonical source for all default configuration values.
Both component classes and Pydantic config classes import from here to
prevent configuration drift.

**Do not define default values anywhere else!**

Architecture Pattern: Shared Defaults Module (Option B)
========================================================
We use a shared defaults module rather than:
- Option A (Required Parameters): Would break standalone component usage
- Option C (Config as Only Truth): Would require config objects for all tests

This pattern supports both:
1. Config-driven usage: RAGConfig.from_yaml() → RAGEngine(embedder=..., chunker=...)
2. Standalone usage: BGEEmbedder() with defaults for quick testing

YAML Configuration Override
============================
Users can override any default in config/rag_config.yaml:

    embeddings:
      model: BAAI/bge-small-en-v1.5  # Override default
      batch_size: 25                  # Override default
      # cache_path omitted → uses DEFAULT_CACHE_DIR

Rationale for Default Values
=============================
See inline comments for each constant explaining why that value was chosen.

Related Files
=============
- src/rag_experiments/config.py - Pydantic config classes (import from here)
- config/rag_config.yaml - User configuration (can override these defaults)
- All component __init__() methods (import from here)
"""

from typing import List

# =============================================================================
# CHUNKING DEFAULTS
# =============================================================================

DEFAULT_CHUNKING_STRATEGY: str = "recursive"
"""Default chunking strategy.

Rationale:
- 'recursive': Semantic-aware chunking that respects natural boundaries (recommended)
- Alternative: 'fixed' for simple character-based chunking
- Recursive produces more coherent chunks for RAG applications
"""

DEFAULT_CHUNK_SIZE: int = 512
"""Default chunk size in characters.

Rationale:
- 512 chars ≈ 128 tokens (typical for English text)
- Good balance between semantic coherence and granularity
- Fits well within embedding model context windows
- Matches LangChain/LlamaIndex recommendations for dense retrieval
"""

DEFAULT_CHUNK_OVERLAP: int = 50
"""Default overlap between chunks in characters.

Rationale:
- ~10% overlap (50/512) prevents information loss at boundaries
- Ensures semantic continuity across chunks
- Standard practice in RAG systems
"""

DEFAULT_RECURSIVE_SEPARATORS: List[str] = ['\n\n', '\n', '. ', '! ', '? ', ' ', '']
"""Default separators for recursive chunking in priority order.

Rationale:
- Prioritizes natural language boundaries (paragraphs → sentences → words)
- Produces more coherent chunks than fixed-size splitting
- Empty string ('') as fallback ensures chunking always succeeds
- Used only by RecursiveChunker (FixedChunker doesn't need separators)
"""

# =============================================================================
# EMBEDDING DEFAULTS
# =============================================================================

DEFAULT_EMBEDDING_MODEL: str = "BAAI/bge-large-en-v1.5"
"""Default embedding model from HuggingFace.

Rationale:
- State-of-the-art performance on MTEB benchmark (as of 2024)
- 1024-dim embeddings (good balance of quality vs size)
- Widely used in production RAG systems
- Licensed for commercial use
- Alternative: BAAI/bge-small-en-v1.5 (384-dim, faster, lower memory)
"""

DEFAULT_EMBEDDING_DIMENSION: int = 1024
"""Embedding dimension for bge-large-en-v1.5.

Rationale:
- Must match DEFAULT_EMBEDDING_MODEL output dimension
- Used for config validation and documentation
- Change if switching to different model (bge-small=384, bge-base=768)
"""

DEFAULT_CACHE_ENABLED: bool = False
"""Enable embedding caching.

Rationale:
- Disabled by default - fresh indexing doesn't benefit from cache
- When enabled, dramatically speeds up re-indexing (100% hit rate for unchanged docs)
- Enable for: local development, incremental indexing
- Disable for: K8s fresh indexing jobs (saves storage), testing
"""

DEFAULT_CACHE_DIR: str = "./data/cache/embeddings/"
"""Cache directory for embedding files.

Rationale:
- Separate from vector database (different purposes)
- Gitignored to avoid committing large binary files
- Trailing slash for consistency
"""

DEFAULT_BATCH_SIZE: int = 256
"""Batch size for embedding generation.

Rationale:
- 256 optimized for 16GB GPUs (Tesla T4 on g4dn.xlarge)
- Maximizes GPU throughput for production indexing workloads
- For smaller GPUs (6-12GB), reduce to 64-128 in config
- For consumer GPUs (6GB), use 25-50 in config
"""

DEFAULT_MAX_CACHE_SIZE_MB: int = 500
"""Maximum embedding cache size in megabytes.

Rationale:
- 500MB prevents unbounded cache growth while allowing large corpora
- Holds ~125K embeddings @ 1024-dim (sufficient for most projects)
- LRU eviction automatically manages cache when limit exceeded
- Set to 0 for unlimited cache (development/testing only)
"""

DEFAULT_BATCH_DELAY_SECONDS = None
"""Delay between embedding batches in seconds (None = auto-detect).

Rationale:
- None triggers auto-detection: 0.1s for MPS (Apple Silicon), 0.0s for CUDA/CPU
- MPS benefits from delay to prevent memory fragmentation
- CUDA and CPU don't need delay
- Users can override for specific hardware
"""

# =============================================================================
# VECTORDB DEFAULTS
# =============================================================================

DEFAULT_VECTORDB_TYPE: str = "chromadb"
"""Vector database type.

Rationale:
- ChromaDB is embedded (no separate server required)
- Good for development and single-machine deployments
- Future: Support for Pinecone, Weaviate, Qdrant (production scale)
"""

DEFAULT_VECTORDB_PATH: str = "./data/chroma_db"
"""ChromaDB persistence directory.

Rationale:
- Local persistence for development
- Gitignored (binary database files)
- Can point to mounted volume in production
"""

DEFAULT_VECTORDB_COLLECTION: str = "documents"
"""Default collection name for ChromaDB.

Rationale:
- Generic naming for flexibility across different document domains
- Single collection can serve multiple document types (filtered by metadata)
"""

# =============================================================================
# RERANKING DEFAULTS
# =============================================================================

DEFAULT_RERANK_STRATEGY: str = "sentence_transformer"
"""Default re-ranking strategy.

Rationale:
- SentenceTransformer (cross-encoder) recommended for best quality/cost balance
- Local model, no API costs
- More accurate than simple similarity filtering
- Alternative strategies: 'similarity' (fast, no model), 'llm' (highest quality, API cost)
"""

DEFAULT_RERANK_TOP_N: int = 5
"""Number of chunks to keep after re-ranking.

Rationale:
- 5 chunks provides good context window for LLM synthesis
- Balances information completeness vs context length
- Can adjust based on model context window and response quality
"""

DEFAULT_SENTENCE_TRANSFORMER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
"""Cross-encoder model for SentenceTransformerReranker.

Rationale:
- MS MARCO trained specifically for passage re-ranking
- MiniLM-L-6 is fast (6 layers) with good quality
- Alternative: ms-marco-MiniLM-L-12-v2 (slower, better quality)
- Licensed for commercial use
"""

DEFAULT_SIMILARITY_CUTOFF: float = 0.7
"""Minimum similarity score for SimilarityReranker (0-1 scale).

Rationale:
- 0.7 is a reasonable threshold for "relevant" chunks
- Higher = more strict (fewer but higher quality chunks)
- Lower = more permissive (more chunks but some may be less relevant)
- Applies only to SimilarityReranker strategy
"""

# =============================================================================
# SYNTHESIS DEFAULTS
# =============================================================================

DEFAULT_LLM_PROVIDER: str = "openai"
"""LLM provider for response synthesis.

Rationale:
- OpenAI has reliable API and good models
- Alternatives: 'anthropic' (Claude), 'mistral' (Mistral AI), 'vllm' (self-hosted)
- vLLM requires endpoint_url parameter (e.g., K8s cluster endpoint)
"""

DEFAULT_LLM_MODEL: str = "gpt-4o-mini"
"""LLM model name for synthesis.

Rationale:
- gpt-4o-mini: Fast, cheap ($0.15/1M input tokens), good quality
- Alternative: gpt-4o ($2.50/1M, higher quality), claude-3-haiku-20240307
- Balance of cost and quality for response generation
"""

DEFAULT_RESPONSE_MODE: str = "tree_summarize"
"""Response synthesis mode for LlamaIndex.

Rationale:
- tree_summarize: Best quality, builds response hierarchically
- Alternatives: 'refine' (iterative), 'compact' (fits in one call), 'simple_summarize'
- See LlamaIndex docs for mode comparison
"""

# =============================================================================
# STORAGE DEFAULTS
# =============================================================================

DEFAULT_RAW_DOCS_PATH: str = "./data/raw/"
"""Directory for raw downloaded documents.

Rationale:
- Raw = unprocessed (PDFs, HTML)
- Separate from processed chunks
- Gitignored (large binary files)
"""

DEFAULT_PROCESSED_DOCS_PATH: str = "./data/processed/"
"""Directory for processed document chunks.

Rationale:
- Processed = extracted text, chunked, with metadata
- Currently unused (chunks stored directly in vectorDB)
- Reserved for future intermediate storage
"""

DEFAULT_S3_BUCKET: str = "rag-experiments"
"""S3 bucket name for backups and production storage.

Rationale:
- Production deployment will use S3 for document storage
- Backups of vectorDB and cache
- Not used in development (local storage only)
"""
