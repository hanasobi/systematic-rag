#!/usr/bin/env python3
"""Embedding pipeline step: Read JSONL chunks, embed, persist as .npz.

Decoupled pipeline step 2/4. Reads self-contained JSONL chunk files
from the chunking step, generates embeddings using the specified model,
and writes .npz files (one per document). Subsequent steps (index, eval)
consume these files alongside the original JSONL for metadata.

Usage:
    # Single model:
    python scripts/pipeline/run_embedding.py \
        --model BAAI/bge-large-en-v1.5 --type bge \
        --chunks data/processed/chunks/recursive_512_50

    # Full matrix from YAML:
    python scripts/pipeline/run_embedding.py \
        --matrix experiments/embedding_matrix.yaml

    # Small dataset for local testing:
    python scripts/pipeline/run_embedding.py \
        --model BAAI/bge-large-en-v1.5 --type bge \
        --chunks data/processed/chunks-small/recursive_512_50
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List

import numpy as np

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from rag_experiments.embedders.bge_embedder import BGEEmbedder  # noqa: E402
from rag_experiments.embedders.e5_embedder import E5Embedder  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent
DEFAULT_CHUNKS = PROJECT_ROOT / "data" / "processed" / "chunks"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "embeddings"


def model_name_to_dir(model_name: str) -> str:
    """Convert HuggingFace model name to directory-safe name.

    Example: BAAI/bge-large-en-v1.5 -> bge-large-en-v1.5
    """
    return model_name.split("/")[-1]


def make_embedder(
    model_type: str,
    model_name: str,
    batch_size: int = 256,
    cache_dir: str = "/tmp/embedding_cache",
):
    """Create an embedder instance from config."""
    if model_type == "bge":
        return BGEEmbedder(
            model_name=model_name,
            batch_size=batch_size,
            cache_dir=cache_dir,
            max_cache_size_mb=0,
        )
    elif model_type == "e5":
        return E5Embedder(
            model_name=model_name,
            batch_size=batch_size,
            cache_dir=cache_dir,
            max_cache_size_mb=0,
        )
    else:
        raise ValueError(f"Unknown embedder type: {model_type}")


def load_chunks(jsonl_path: Path) -> List[Dict[str, Any]]:
    """Load chunks from a JSONL file.

    Returns list of chunk dicts with 'content' and 'metadata' keys.
    """
    chunks = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def embed_document(
    chunks: List[Dict[str, Any]],
    embedder,
) -> np.ndarray:
    """Embed all chunks from a single document.

    Args:
        chunks: List of chunk dicts with 'content' key
        embedder: Embedder instance with embed() method

    Returns:
        Numpy array of shape (num_chunks, embedding_dim)
    """
    if not chunks:
        return np.array([]).reshape(0, 0)

    texts = [chunk["content"] for chunk in chunks]
    embeddings = embedder.embed(texts, query_mode=False)

    return embeddings


def run_embedding_config(
    embedder,
    model_name: str,
    chunks_dir: Path,
    output_dir: Path,
    chunking_config: str = "",
    force: bool = False,
) -> Dict[str, Any]:
    """Run embedding for a single model against one chunking config.

    Args:
        embedder: Initialized embedder instance
        model_name: Full model name (e.g., BAAI/bge-large-en-v1.5)
        chunks_dir: Directory with JSONL chunk files from chunking step
        output_dir: Base output directory for embeddings
        chunking_config: Chunking config name (e.g., recursive_512_50)
        force: Overwrite existing results

    Returns:
        Manifest dict with statistics
    """
    dir_name = model_name_to_dir(model_name)
    if chunking_config:
        model_dir = output_dir / chunking_config / dir_name
    else:
        model_dir = output_dir / dir_name

    # Check if already exists
    manifest_path = model_dir / "manifest.json"
    if manifest_path.exists() and not force:
        logger.info(
            f"Skipping {dir_name} (exists, use --force to overwrite)"
        )
        with open(manifest_path) as f:
            return json.load(f)

    model_dir.mkdir(parents=True, exist_ok=True)

    # Find all JSONL files
    jsonl_files = sorted(chunks_dir.glob("*.jsonl"))

    if not jsonl_files:
        logger.warning(f"No JSONL files found in {chunks_dir}")
        return {"documents_processed": 0, "total_chunks_embedded": 0}

    logger.info(
        f"Embedding {len(jsonl_files)} documents with {model_name} ..."
    )

    total_chunks = 0
    docs_processed = 0
    docs_failed = 0
    start_time = time.time()

    for jsonl_path in jsonl_files:
        doc_name = jsonl_path.stem  # e.g., shared__service-docs__s3__faq.html
        npz_path = model_dir / f"{doc_name}.npz"

        try:
            chunks = load_chunks(jsonl_path)

            if not chunks:
                logger.warning(f"No chunks in {jsonl_path.name}")
                continue

            embeddings = embed_document(chunks, embedder)

            # Save embeddings as compressed numpy
            np.savez_compressed(npz_path, embeddings=embeddings)

            total_chunks += len(chunks)
            docs_processed += 1

            if docs_processed % 20 == 0:
                logger.info(
                    f"  Progress: {docs_processed}/{len(jsonl_files)} docs, "
                    f"{total_chunks} chunks embedded"
                )

        except Exception as e:
            logger.error(f"Failed to embed {doc_name}: {e}")
            docs_failed += 1

    elapsed = time.time() - start_time

    # Get embedding dimension from embedder
    dimension = embedder.dimension

    # Write manifest
    manifest = {
        "model_name": model_name,
        "model_dir": dir_name,
        "embedding_dimension": dimension,
        "chunks_dir": str(chunks_dir),
        "documents_processed": docs_processed,
        "documents_failed": docs_failed,
        "total_chunks_embedded": total_chunks,
        "avg_chunks_per_doc": round(
            total_chunks / max(docs_processed, 1), 1
        ),
        "elapsed_seconds": round(elapsed, 1),
        "chunks_per_second": round(
            total_chunks / max(elapsed, 0.001), 1
        ),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info(
        f"{dir_name}: {total_chunks} chunks from "
        f"{docs_processed} docs in {elapsed:.1f}s "
        f"({total_chunks / max(elapsed, 0.001):.0f} chunks/s)"
    )

    return manifest


def load_matrix(matrix_path: Path) -> List[Dict[str, Any]]:
    """Load embedding matrix from YAML config."""
    try:
        import yaml
    except ImportError:
        raise ImportError("PyYAML required. Install with: pip install pyyaml")

    with open(matrix_path) as f:
        config = yaml.safe_load(f)

    return config.get("matrix", [])


def main():
    parser = argparse.ArgumentParser(
        description="Run embedding pipeline step"
    )

    # Single model mode
    parser.add_argument(
        "--model", type=str,
        help="HuggingFace model name (e.g., BAAI/bge-large-en-v1.5)"
    )
    parser.add_argument(
        "--type", dest="model_type", choices=["bge", "e5"],
        help="Embedder type"
    )

    # Matrix mode
    parser.add_argument(
        "--matrix", type=Path,
        help="YAML file with embedding matrix config"
    )

    # Common options
    parser.add_argument(
        "--chunks", type=Path, default=DEFAULT_CHUNKS,
        help=f"Chunking config directory with JSONL files (default: {DEFAULT_CHUNKS})"
    )
    parser.add_argument(
        "--chunking-config", type=str, default=None,
        help="Chunking config name (auto-derived from --chunks path if omitted)"
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help=f"Output directory (default: {DEFAULT_OUTPUT})"
    )
    parser.add_argument(
        "--batch-size", type=int, default=256,
        help="Embedding batch size (default: 256, reduce for smaller GPUs)"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite existing results"
    )

    args = parser.parse_args()

    # Determine configs to run
    configs = []
    if args.matrix:
        configs = load_matrix(args.matrix)
    elif args.model and args.model_type:
        configs = [{
            "model": args.model,
            "type": args.model_type,
            "batch_size": args.batch_size,
        }]
    else:
        parser.error(
            "Provide either --matrix or --model/--type"
        )

    chunks_dir = args.chunks
    if not chunks_dir.is_absolute():
        chunks_dir = PROJECT_ROOT / chunks_dir

    # Derive chunking config from chunks path if not provided
    chunking_config = args.chunking_config
    if not chunking_config:
        chunking_config = chunks_dir.name  # e.g., recursive_512_50

    logger.info(f"Chunks: {chunks_dir}")
    logger.info(f"Chunking config: {chunking_config}")
    logger.info(f"Output: {args.output}")
    logger.info(f"Models: {len(configs)}")

    results = []

    for cfg in configs:
        model_name = cfg["model"]
        model_type = cfg["type"]
        batch_size = cfg.get("batch_size", args.batch_size)

        logger.info(f"\n{'='*60}")
        logger.info(f"Model: {model_name} ({model_type})")
        logger.info(f"{'='*60}")

        embedder = make_embedder(
            model_type=model_type,
            model_name=model_name,
            batch_size=batch_size,
        )

        manifest = run_embedding_config(
            embedder=embedder,
            model_name=model_name,
            chunks_dir=chunks_dir,
            output_dir=args.output,
            chunking_config=chunking_config,
            force=args.force,
        )
        results.append(manifest)

    # Print summary table
    print(f"\n{'='*70}")
    print(
        f"{'Model':<25} {'Docs':>5} {'Chunks':>8} "
        f"{'Dim':>5} {'Rate':>10}"
    )
    print(f"{'-'*70}")
    for r in results:
        name = model_name_to_dir(r.get("model_name", "unknown"))
        print(
            f"{name:<25} {r.get('documents_processed', 0):>5} "
            f"{r.get('total_chunks_embedded', 0):>8} "
            f"{r.get('embedding_dimension', 0):>5} "
            f"{r.get('chunks_per_second', 0):>8.0f}/s"
        )
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
