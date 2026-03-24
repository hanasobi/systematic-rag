"""E5-Large embedding implementation with instruction prefix handling and file cache.

This module provides the E5Embedder implementation using sentence transformers
with disk-based caching and proper instruction prefix handling for E5 models.
"""

from pathlib import Path
from typing import List, Union, Optional, cast
import hashlib
import logging
import json
import time
from datetime import datetime

import numpy as np
from sentence_transformers import SentenceTransformer

from ..base import Embedder
from ..defaults import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_CACHE_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_CACHE_SIZE_MB,
    DEFAULT_BATCH_DELAY_SECONDS
)

logger = logging.getLogger(__name__)


class E5Embedder(Embedder):
    """E5-Large-v2 embedding implementation with instruction prefix handling and file-based cache.

    Uses sentence-transformers intfloat/e5-large-v2 model to convert text
    into vector embeddings. E5 models were trained with instruction prefixes:
    - "passage: " for documents (query_mode=False)
    - "query: " for search queries (query_mode=True)

    These prefixes are CRITICAL for performance - without them, E5 performance
    drops 2-5 points on retrieval tasks.

    Implements MD5-based disk cache (including query_mode in key) to avoid
    re-embedding identical text. Processes embeddings in configurable batches
    to prevent GPU memory overflow on large documents.

    Args:
        model_name: Name of sentence-transformers model
            (default from defaults.DEFAULT_EMBEDDING_MODEL)
        cache_dir: Directory for caching embeddings
            (default from defaults.DEFAULT_CACHE_DIR)
        batch_size: Number of texts to embed per batch
            (default from defaults.DEFAULT_BATCH_SIZE, prevents GPU OOM)
        max_cache_size_mb: Maximum cache size in MB
            (default from defaults.DEFAULT_MAX_CACHE_SIZE_MB, 0 = unlimited)
        batch_delay_seconds: Delay between batches in seconds
            (default from defaults.DEFAULT_BATCH_DELAY_SECONDS, None = auto-detect)

    Note:
        Default values imported from defaults.py (single source of truth).
        Users can override via config or constructor arguments.

    Example:
        >>> embedder = E5Embedder(batch_size=50)
        >>> # Document embedding (indexing)
        >>> doc_emb = embedder.embed("Lambda is a serverless compute service", query_mode=False)
        >>> # Query embedding (retrieval)
        >>> query_emb = embedder.embed("What is Lambda?", query_mode=True)
        >>> # These will produce DIFFERENT embeddings due to different prefixes
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        cache_dir: str = DEFAULT_CACHE_DIR,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_cache_size_mb: int = DEFAULT_MAX_CACHE_SIZE_MB,
        batch_delay_seconds: Optional[float] = DEFAULT_BATCH_DELAY_SECONDS
    ):
        """Initialize embedder with model and cache.

        Args:
            model_name: Name of sentence-transformers model
            cache_dir: Directory for caching embeddings
            batch_size: Number of texts to embed per batch (prevents GPU memory overflow)
            max_cache_size_mb: Maximum cache size in MB (0 = unlimited, evicts LRU)
            batch_delay_seconds: Delay between batches in seconds.
                None = auto-detect based on device, 0.0 = no delay,
                0.1 = typical for MPS to prevent memory fragmentation
        """
        logger.info("=" * 70)
        logger.info("EMBEDDER INITIALIZATION (Runtime Verification)")
        logger.info("=" * 70)
        logger.info(f"Model requested: {model_name}")

        self.model_name = model_name

        # Explicitly set device (MPS for Apple Silicon, CUDA for NVIDIA, CPU as fallback)
        import torch
        if torch.backends.mps.is_available():
            device = 'mps'
        elif torch.cuda.is_available():
            device = 'cuda'
        else:
            device = 'cpu'

        logger.info(f"Device selected: {device}")
        logger.info("Loading model from HuggingFace...")

        self.model = SentenceTransformer(model_name, device=device)

        # VERIFICATION: Confirm what was actually loaded
        actual_dim = self.model.get_sentence_embedding_dimension()
        logger.info(f"Model loaded successfully: {model_name}")
        logger.info(f"  Actual dimension: {actual_dim}")
        logger.info(f"  Actual device: {self.model.device}")
        logger.info(f"  Model type: {type(self.model).__name__}")

        # Validate dimension matches expected for known models
        expected_dims = {
            'bge-small': 384,
            'bge-base': 768,
            'bge-large': 1024,
            'e5-small': 384,
            'e5-base': 768,
            'e5-large': 1024,
        }

        for model_key, expected_dim in expected_dims.items():
            if model_key in model_name.lower():
                if actual_dim != expected_dim:
                    logger.error("DIMENSION MISMATCH!")
                    logger.error(f"   Expected {expected_dim} for {model_key}")
                    logger.error(f"   Got {actual_dim}")
                    raise ValueError(
                        f"Embedding dimension mismatch: expected {expected_dim} "
                        f"for {model_name}, got {actual_dim}"
                    )
                logger.info(f"Dimension validated: {actual_dim} matches {model_key}")
                break
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.batch_size = batch_size
        self.max_cache_size_mb = max_cache_size_mb

        # Statistics automatically reset per instance
        self._cache_stats = {
            "hits": 0,
            "misses": 0,
            "total_requests": 0
        }

        logger.info(f"Cache directory: {self.cache_dir}")
        logger.info(f"Batch size: {self.batch_size}")
        logger.info(f"Max cache size: {self.max_cache_size_mb} MB")

        # Auto-detect device and set appropriate batch delay
        if batch_delay_seconds is None:
            device = str(self.model.device)
            if 'mps' in device.lower():
                # MPS (Apple Silicon) needs delay to prevent memory fragmentation
                self.batch_delay_seconds = 0.1
                logger.info(
                    "MPS device detected - enabling 0.1s inter-batch delay "
                    "to prevent memory fragmentation"
                )
            else:
                # CUDA/CPU don't need delay
                self.batch_delay_seconds = 0.0
        else:
            self.batch_delay_seconds = batch_delay_seconds
            if batch_delay_seconds > 0:
                logger.info(f"Using configured batch delay: {self.batch_delay_seconds}s")

        # Validate cache model matches current model
        if self.cache_dir:
            self._validate_or_init_cache()

        logger.info("=" * 70)

    @property
    def dimension(self) -> int:
        """Return the embedding dimension of the model.

        Returns:
            The dimensionality of embedding vectors produced by this model.
        """
        return self.model.get_sentence_embedding_dimension()

    def _add_prefix(self, text: str, query_mode: bool) -> str:
        """Add E5 instruction prefix to text.

        E5 models were trained with instruction prefixes that shift embeddings
        into different semantic spaces for queries vs documents:
        - "passage: " for documents/passages (indexing)
        - "query: " for search queries (retrieval)

        Args:
            text: Text to add prefix to
            query_mode: If True, add "query: " prefix. If False, add "passage: " prefix.

        Returns:
            Text with appropriate prefix prepended

        Example:
            >>> self._add_prefix("Lambda functions", query_mode=False)
            "passage: Lambda functions"
            >>> self._add_prefix("What is Lambda?", query_mode=True)
            "query: What is Lambda?"
        """
        prefix = "query: " if query_mode else "passage: "
        return f"{prefix}{text}"

    def _cache_key(self, text: str, query_mode: bool) -> str:
        """Generate cache key from text and query_mode using MD5 hash.

        CRITICAL: Cache key MUST include query_mode because E5 produces different
        embeddings for the same text with different prefixes. Without this,
        we would incorrectly return passage embeddings for query requests.

        Args:
            text: Text to generate key for
            query_mode: Query mode flag (affects prefix)

        Returns:
            MD5 hex digest string

        Example:
            >>> # Same text, different query_mode -> different cache keys
            >>> key1 = self._cache_key("Lambda", query_mode=False)
            >>> key2 = self._cache_key("Lambda", query_mode=True)
            >>> assert key1 != key2  # Must be different!
        """
        # Include query_mode in cache key to prevent collisions
        cache_input = f"{text}|qm={query_mode}"
        return hashlib.md5(cache_input.encode('utf-8')).hexdigest()

    def _validate_or_init_cache(self) -> None:
        """Validate cache model matches current model, or initialize new cache.

        Checks if .model_info.json exists and matches current model.
        Warns user if model has changed to prevent dimension mismatch errors.
        Creates .model_info.json on first run.
        """
        model_info_path = self.cache_dir / ".model_info.json"

        if model_info_path.exists():
            # Cache exists - validate model matches
            with open(model_info_path) as f:
                cached_info = json.load(f)

            if cached_info["model_name"] != self.model_name:
                logger.warning(
                    f"Embedding model changed from '{cached_info['model_name']}' "
                    f"to '{self.model_name}'. Previous cache is incompatible "
                    f"(dimension mismatch: {cached_info['dimension']} vs "
                    f"{self.model.get_sentence_embedding_dimension()}). "
                    f"Clear cache before re-indexing:\n"
                    f"  rm -rf {self.cache_dir}/*.npy"
                )
        else:
            # First run - create model info
            self._write_model_info()

    def _write_model_info(self) -> None:
        """Write current model metadata to cache directory.

        Creates .model_info.json with model name, dimension, timestamp, and cache version.
        This metadata is used to detect model changes and prevent dimension mismatches.
        """
        model_info = {
            "model_name": self.model_name,
            "dimension": self.model.get_sentence_embedding_dimension(),
            "created_at": datetime.now().isoformat(),
            "cache_version": "1.0"
        }

        model_info_path = self.cache_dir / ".model_info.json"
        with open(model_info_path, 'w') as f:
            json.dump(model_info, f, indent=2)

        logger.info(f"Initialized cache for model {self.model_name}")

    def get_cache_stats(self) -> dict:
        """Get cache statistics for this indexing session.

        Statistics are per-instance and reset when a new E5Embedder is created.
        This means each indexing script run gets fresh statistics.

        Returns:
            dict: Cache statistics including:
                - cache_hits (int): Number of embeddings loaded from cache
                - cache_misses (int): Number of embeddings generated fresh
                - total_requests (int): Total embed requests
                - hit_rate (float): Percentage of cache hits (0.0-1.0)
                - cache_size_mb (float): Total disk space used by cache
                - num_cached_embeddings (int): Total number of cached embeddings
                - is_fresh_cache (bool): True if likely initial indexing (hit rate < 10%)

        Example:
            >>> stats = embedder.get_cache_stats()
            >>> print(f"Hit rate: {stats['hit_rate']:.1%}")
            Hit rate: 94.5%
        """
        total = max(1, self._cache_stats["total_requests"])
        hit_rate = self._cache_stats["hits"] / total

        # Detect if this is likely initial indexing
        # Low hit rate (<10%) indicates fresh indexing
        is_fresh_cache = hit_rate < 0.1

        return {
            "cache_hits": self._cache_stats["hits"],
            "cache_misses": self._cache_stats["misses"],
            "total_requests": self._cache_stats["total_requests"],
            "hit_rate": hit_rate,
            "cache_size_mb": self._get_cache_size_mb(),
            "num_cached_embeddings": len(list(self.cache_dir.glob("*.npy"))),
            "is_fresh_cache": is_fresh_cache
        }

    def _get_cache_size_mb(self) -> float:
        """Calculate total cache size in MB.

        Returns:
            float: Cache size in megabytes (sum of all .npy files)
        """
        if not self.cache_dir.exists():
            return 0.0

        total_bytes = sum(
            f.stat().st_size
            for f in self.cache_dir.glob("*.npy")
        )
        return total_bytes / (1024 * 1024)

    def _evict_lru_if_needed(self) -> None:
        """Evict least recently used cache entries if size exceeds limit.

        Uses filesystem access time (atime) to determine least recently used.
        Evicts oldest files until cache size is under 90% of limit (prevents thrashing).

        This provides passive orphan cleanup - cache entries for deleted documents
        will have old atime and be evicted first.
        """
        if self.max_cache_size_mb == 0:
            return  # Unlimited cache

        current_size_mb = self._get_cache_size_mb()
        if current_size_mb <= self.max_cache_size_mb:
            return  # Under limit

        # Get all cache files sorted by access time (oldest first)
        cache_files = sorted(
            self.cache_dir.glob("*.npy"),
            key=lambda f: f.stat().st_atime
        )

        # Calculate bytes to free (target 90% of limit to avoid thrashing)
        target_size_mb = self.max_cache_size_mb * 0.9
        bytes_to_free = (current_size_mb - target_size_mb) * 1024 * 1024
        bytes_freed = 0
        files_evicted = 0

        # Evict oldest files until under target
        for cache_file in cache_files:
            if bytes_freed >= bytes_to_free:
                break

            file_size = cache_file.stat().st_size
            cache_file.unlink()
            bytes_freed += file_size
            files_evicted += 1

        logger.info(
            f"LRU eviction: removed {files_evicted} oldest cache entries "
            f"({bytes_freed / (1024*1024):.1f} MB freed, "
            f"cache now {self._get_cache_size_mb():.1f} MB)"
        )

    def _load_embedding(self, cache_key: str) -> Optional[np.ndarray]:
        """Load embedding from cache and update access time for LRU tracking.

        Args:
            cache_key: MD5 hash of text+query_mode

        Returns:
            Cached embedding or None if not found
        """
        cache_path = self.cache_dir / f"{cache_key}.npy"

        if not cache_path.exists():
            return None

        # Update access time for LRU tracking
        cache_path.touch()

        return np.load(cache_path)

    def _save_embedding(self, cache_key: str, embedding: np.ndarray) -> None:
        """Save embedding to cache.

        Note: LRU eviction is now called once at the end of embed() method
        instead of after every save to avoid O(n*m) stat() calls where n is
        number of embeddings and m is number of cached files.

        Args:
            cache_key: MD5 hash of text+query_mode
            embedding: Embedding vector to cache
        """
        cache_path = self.cache_dir / f"{cache_key}.npy"
        np.save(cache_path, embedding)

    def embed(self, texts: Union[str, List[str]], query_mode: bool = False) -> np.ndarray:
        """Embed texts with E5 instruction prefix handling and caching.

        E5 models were trained with instruction prefixes:
        - query_mode=False -> "passage: " prefix (for document indexing)
        - query_mode=True -> "query: " prefix (for search queries)

        Checks cache for each text+query_mode combination first. Only embeds texts
        not found in cache. Saves newly generated embeddings to cache.

        Note: While the base class signature specifies List[str], this implementation
        also supports single string input for convenience.

        Args:
            texts: Single text string or list of text strings
            query_mode: If True, use "query: " prefix (retrieval).
                       If False, use "passage: " prefix (indexing).
                       Default: False (document mode)

        Returns:
            Numpy array of embeddings:
            - Single text: shape (embedding_dim,)
            - Multiple texts: shape (num_texts, embedding_dim)

        Example:
            >>> embedder = E5Embedder()
            >>> # Document embedding
            >>> doc_emb = embedder.embed("Lambda is serverless", query_mode=False)
            >>> # Query embedding (DIFFERENT from document embedding!)
            >>> query_emb = embedder.embed("Lambda is serverless", query_mode=True)
            >>> assert not np.allclose(doc_emb, query_emb)  # Should be different!
        """
        # Handle single string input
        single_input = isinstance(texts, str)
        if single_input:
            texts_list: List[str] = [cast(str, texts)]
        else:
            texts_list = cast(List[str], texts)

        embeddings: List[Optional[np.ndarray]] = []
        texts_to_embed = []
        indices_to_embed = []

        # Check cache for each text and track statistics
        for i, text in enumerate(texts_list):
            self._cache_stats["total_requests"] += 1
            cache_key = self._cache_key(text, query_mode)
            cached_embedding = self._load_embedding(cache_key)

            if cached_embedding is not None:
                # Cache hit
                self._cache_stats["hits"] += 1
                embeddings.append(cached_embedding)
                logger.debug(f"Cache HIT for text {i} (query_mode={query_mode})")
            else:
                # Cache miss
                self._cache_stats["misses"] += 1
                embeddings.append(None)
                texts_to_embed.append(text)
                indices_to_embed.append(i)
                logger.debug(f"Cache MISS for text {i} (query_mode={query_mode})")

        # Embed uncached texts in batches to prevent GPU memory overflow
        if texts_to_embed:
            logger.info(
                f"Embedding {len(texts_to_embed)}/{len(texts_list)} texts "
                f"({len(texts_list) - len(texts_to_embed)} cached) "
                f"with {'query' if query_mode else 'passage'} prefix"
            )

            # Add E5 instruction prefixes to all texts before embedding
            prefixed_texts = [self._add_prefix(text, query_mode) for text in texts_to_embed]

            # Process in batches
            all_new_embeddings = []
            num_batches = (len(prefixed_texts) + self.batch_size - 1) // self.batch_size

            for batch_idx in range(0, len(prefixed_texts), self.batch_size):
                batch_end = min(batch_idx + self.batch_size, len(prefixed_texts))
                batch = prefixed_texts[batch_idx:batch_end]
                batch_num = (batch_idx // self.batch_size) + 1

                logger.info(
                    f"Processing batch {batch_num}/{num_batches} "
                    f"({len(batch)} texts)"
                )

                batch_embeddings = self.model.encode(batch, show_progress_bar=False)
                all_new_embeddings.append(batch_embeddings)

                # Add delay between batches if configured (helps MPS memory management)
                if self.batch_delay_seconds > 0:
                    time.sleep(self.batch_delay_seconds)

            # Combine all batches
            if all_new_embeddings:
                new_embeddings = np.vstack(all_new_embeddings)
            else:
                new_embeddings = np.array([])

            # Cache new embeddings and insert into results
            # CRITICAL: Cache with original text (no prefix), but include query_mode in key
            for idx, text, emb in zip(indices_to_embed, texts_to_embed, new_embeddings):
                cache_key = self._cache_key(text, query_mode)
                self._save_embedding(cache_key, emb)
                embeddings[idx] = emb
                logger.debug(f"Cached embedding for text {idx} (query_mode={query_mode})")

            # Run LRU eviction check ONCE after saving all new embeddings
            # This avoids O(n*m) complexity where n = new embeddings, m = cached files
            self._evict_lru_if_needed()
        else:
            logger.info(f"All {len(texts_list)} texts loaded from cache")

        # Convert to numpy array
        if not embeddings:
            # Empty input - return empty 2D array with correct shape and dtype
            result = np.array([]).reshape(0, 1024).astype(np.float32)
        else:
            result = np.array(embeddings)

        # Return single embedding if single input
        if single_input:
            return result[0]

        return result
