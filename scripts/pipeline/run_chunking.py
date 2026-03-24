#!/usr/bin/env python3
"""Chunking pipeline step: Load documents, chunk, persist as JSONL.

Decoupled pipeline step 1/4. Loads raw documents, merges sidecar
metadata into each chunk, and writes self-contained JSONL files.
Subsequent steps (embed, index, eval) consume these files.

Usage:
    # Single config:
    python scripts/pipeline/run_chunking.py \
        --strategy recursive --size 512 --overlap 50

    # Full matrix from YAML:
    python scripts/pipeline/run_chunking.py \
        --matrix experiments/chunking_matrix.yaml

    # Small dataset for local testing:
    python scripts/pipeline/run_chunking.py \
        --strategy recursive --size 512 --overlap 50 \
        --source data/raw/small
"""

import argparse
import json
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from rag_experiments.chunkers.fixed_chunker import FixedChunker  # noqa: E402
from rag_experiments.chunkers.recursive_chunker import RecursiveChunker  # noqa: E402
from rag_experiments.loaders.pdf_loader import PDFLoader  # noqa: E402
from rag_experiments.loaders.html_loader import HTMLLoader  # noqa: E402
from rag_experiments.metadata import (  # noqa: E402
    SidecarMetadata,
    DocumentMetadata,
    ChunkMetadata,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent.parent
DEFAULT_SOURCE = PROJECT_ROOT / "data" / "raw" / "aws"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "chunks"


def make_chunker(strategy: str, chunk_size: int, overlap: int):
    """Create a chunker instance from config."""
    if strategy == "fixed":
        return FixedChunker(chunk_size=chunk_size, overlap=overlap)
    elif strategy == "recursive":
        return RecursiveChunker(
            chunk_size=chunk_size, chunk_overlap=overlap
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def doc_to_jsonl_name(rel_path: Path) -> str:
    """Convert relative doc path to flat JSONL filename.

    Example: shared/service-docs/sagemaker/faq.html
          -> shared__service-docs__sagemaker__faq.html.jsonl
    """
    return str(rel_path).replace("/", "__").replace("\\", "__") + ".jsonl"


def load_sidecar(doc_path: Path) -> Optional[SidecarMetadata]:
    """Load .meta.json sidecar if it exists."""
    sidecar_path = Path(str(doc_path) + ".meta.json")
    if not sidecar_path.exists():
        return None
    try:
        with open(sidecar_path) as f:
            data = json.load(f)
        return SidecarMetadata(**data)
    except Exception as e:
        logger.warning(f"Failed to load sidecar for {doc_path.name}: {e}")
        return None


def chunk_document(
    doc_path: Path,
    source_dir: Path,
    chunker,
) -> List[Dict[str, Any]]:
    """Load, merge metadata, and chunk a single document.

    Returns list of chunk dicts with embedded metadata.
    """
    suffix = doc_path.suffix.lower()

    # Load document
    if suffix == ".pdf":
        loader = PDFLoader()
    elif suffix in (".html", ".htm"):
        loader = HTMLLoader()
    else:
        return []

    result = loader.load(doc_path)
    content = result["content"]
    raw_meta = result["metadata"]

    # Build DocumentMetadata
    doc_meta = DocumentMetadata(
        source=str(doc_path.relative_to(source_dir)),
        type=raw_meta["type"],
        characters=raw_meta["characters"],
        pages=raw_meta.get("pages"),
        page_boundaries=raw_meta.get("page_boundaries"),
        extraction_method=raw_meta.get("extraction_method"),
    )

    # Load sidecar
    sidecar = load_sidecar(doc_path)

    # Merge metadata via ChunkMetadata.from_sources()
    chunk_meta = ChunkMetadata.from_sources(
        document_meta=doc_meta,
        sidecar_meta=sidecar,
        file_path=doc_path,
    )

    # Build metadata dict for chunks (flat, serializable)
    # Exclude doc-level fields that shouldn't be duplicated per chunk
    exclude = {"indexed_at", "page_boundaries"}
    base_meta = {}
    for key, val in chunk_meta.model_dump().items():
        if val is not None and key not in exclude:
            base_meta[key] = val

    # Chunk the text
    chunks = chunker.chunk(content, metadata=base_meta)

    return chunks


def _init_worker():
    """Initialize logging in worker processes (ProcessPoolExecutor)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s [%(process)d]: %(message)s",
        force=True,
    )


def run_chunking_config(
    strategy: str,
    chunk_size: int,
    overlap: int,
    source_dir: Path,
    output_dir: Path,
    force: bool = False,
) -> Dict[str, Any]:
    """Run chunking for a single configuration.

    Args:
        strategy: 'fixed' or 'recursive'
        chunk_size: Chunk size in characters
        overlap: Overlap in characters
        source_dir: Directory with raw documents
        output_dir: Base output directory
        force: Overwrite existing results

    Returns:
        Summary dict with statistics
    """
    config_name = f"{strategy}_{chunk_size}_{overlap}"
    config_dir = output_dir / config_name

    # Check if already exists
    manifest_path = config_dir / "manifest.json"
    if manifest_path.exists() and not force:
        logger.info(f"Skipping {config_name} (exists, use --force to overwrite)")
        with open(manifest_path) as f:
            return json.load(f)

    config_dir.mkdir(parents=True, exist_ok=True)

    chunker = make_chunker(strategy, chunk_size, overlap)

    # Find all documents
    doc_files = sorted(
        f for f in source_dir.rglob("*")
        if f.is_file()
        and f.suffix.lower() in (".pdf", ".html", ".htm")
        and not f.name.endswith(".meta.json")
    )

    if not doc_files:
        logger.warning(f"No documents found in {source_dir}")
        return {"documents_processed": 0, "total_chunks": 0}

    logger.info(
        f"Chunking {len(doc_files)} documents with "
        f"{config_name} ..."
    )

    total_chunks = 0
    docs_processed = 0
    docs_failed = 0
    start_time = time.time()

    for doc_path in doc_files:
        rel_path = doc_path.relative_to(source_dir)
        jsonl_name = doc_to_jsonl_name(rel_path)
        jsonl_path = config_dir / jsonl_name

        try:
            chunks = chunk_document(doc_path, source_dir, chunker)

            # Write JSONL
            with open(jsonl_path, "w") as f:
                for chunk in chunks:
                    f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

            total_chunks += len(chunks)
            docs_processed += 1

        except Exception as e:
            logger.error(f"Failed to chunk {rel_path}: {e}")
            docs_failed += 1

    elapsed = time.time() - start_time

    # Write manifest
    manifest = {
        "strategy": strategy,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "documents_processed": docs_processed,
        "documents_failed": docs_failed,
        "total_chunks": total_chunks,
        "avg_chunks_per_doc": round(
            total_chunks / max(docs_processed, 1), 1
        ),
        "elapsed_seconds": round(elapsed, 1),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(source_dir),
    }

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info(
        f"{config_name}: {total_chunks} chunks from "
        f"{docs_processed} docs in {elapsed:.1f}s"
    )

    return manifest


def load_matrix(matrix_path: Path) -> List[Dict[str, Any]]:
    """Load chunking matrix from YAML config."""
    try:
        import yaml
    except ImportError:
        raise ImportError("PyYAML required. Install with: pip install pyyaml")

    with open(matrix_path) as f:
        config = yaml.safe_load(f)

    return config.get("matrix", [])


def main():
    parser = argparse.ArgumentParser(
        description="Run chunking pipeline step"
    )

    # Single config mode
    parser.add_argument("--strategy", choices=["fixed", "recursive"])
    parser.add_argument("--size", type=int, help="Chunk size in characters")
    parser.add_argument("--overlap", type=int, help="Overlap in characters")

    # Matrix mode
    parser.add_argument(
        "--matrix", type=Path,
        help="YAML file with chunking matrix config"
    )

    # Common options
    parser.add_argument(
        "--source", type=Path, default=DEFAULT_SOURCE,
        help=f"Source document directory (default: {DEFAULT_SOURCE})"
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help=f"Output directory (default: {DEFAULT_OUTPUT})"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite existing results"
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Parallel workers (one per config, default: 1)"
    )

    args = parser.parse_args()

    # Determine configs to run
    configs = []
    if args.matrix:
        configs = load_matrix(args.matrix)
    elif args.strategy and args.size is not None and args.overlap is not None:
        configs = [{
            "strategy": args.strategy,
            "chunk_size": args.size,
            "overlap": args.overlap,
        }]
    else:
        parser.error(
            "Provide either --matrix or --strategy/--size/--overlap"
        )

    source = args.source
    if not source.is_absolute():
        source = PROJECT_ROOT / source

    logger.info(f"Source: {source}")
    logger.info(f"Output: {args.output}")
    logger.info(f"Configs: {len(configs)}")

    # Run configs (parallel or sequential)
    workers = min(args.workers, len(configs))
    results = []

    if workers > 1:
        logger.info(f"Running {len(configs)} configs with {workers} workers")
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker
        ) as pool:
            futures = {
                pool.submit(
                    run_chunking_config,
                    strategy=cfg["strategy"],
                    chunk_size=cfg["chunk_size"],
                    overlap=cfg["overlap"],
                    source_dir=source,
                    output_dir=args.output,
                    force=args.force,
                ): cfg
                for cfg in configs
            }
            for future in as_completed(futures):
                cfg = futures[future]
                name = f"{cfg['strategy']}_{cfg['chunk_size']}_{cfg['overlap']}"
                try:
                    results.append(future.result())
                except Exception as e:
                    logger.error(f"Config {name} failed: {e}")
    else:
        for cfg in configs:
            manifest = run_chunking_config(
                strategy=cfg["strategy"],
                chunk_size=cfg["chunk_size"],
                overlap=cfg["overlap"],
                source_dir=source,
                output_dir=args.output,
                force=args.force,
            )
            results.append(manifest)

    # Print summary table
    print(f"\n{'='*60}")
    print(f"{'Config':<25} {'Docs':>5} {'Chunks':>8} {'Avg':>6}")
    print(f"{'-'*60}")
    for r in results:
        name = f"{r['strategy']}_{r['chunk_size']}_{r['overlap']}"
        print(
            f"{name:<25} {r['documents_processed']:>5} "
            f"{r['total_chunks']:>8} "
            f"{r.get('avg_chunks_per_doc', 0):>6.1f}"
        )
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
