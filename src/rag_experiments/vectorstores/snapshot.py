"""Snapshot restore utility for vector databases.

Downloads and extracts .tar.gz snapshots created by the indexing pipeline.
Supports local files and S3 URIs. Works with ChromaDB, Qdrant, and Weaviate.

Usage:
    from rag_experiments.vectorstores.snapshot import restore_snapshot

    # ChromaDB (default):
    db_path = restore_snapshot("path/to/chromadb_db.tar.gz", dest_dir="indexes/")

    # Qdrant:
    db_path = restore_snapshot("path/to/qdrant_db.tar.gz", dest_dir="indexes/",
                               db_type="qdrant")

    # From S3:
    db_path = restore_snapshot(
        "s3://bucket/indexes/config/chromadb_db.tar.gz",
        dest_dir="indexes/",
    )
"""

import logging
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Union

logger = logging.getLogger(__name__)

# Mapping from db_type to expected directory name inside the archive
DB_DIR_NAMES = {
    "chromadb": "chromadb_db",
    "qdrant": "qdrant_db",
    "weaviate": "weaviate_db",
}

# Legacy ChromaDB archives used "chroma_db" as arcname
LEGACY_CHROMA_DIR = "chroma_db"


def restore_snapshot(
    source: Union[str, Path],
    dest_dir: Union[str, Path],
    db_type: str = "chromadb",
    force: bool = False,
) -> Path:
    """Restore a vector database snapshot from .tar.gz archive.

    Args:
        source: Path to local .tar.gz file or S3 URI
            (e.g., "s3://bucket/path/chromadb_db.tar.gz")
        dest_dir: Directory to extract into. The DB data will be
            at dest_dir/{db_type}_db/
        db_type: Vector database type ("chromadb", "qdrant", "weaviate")
        force: Overwrite existing restore if present

    Returns:
        Path to the extracted database directory (e.g., dest_dir/chromadb_db/)

    Raises:
        FileNotFoundError: If local source file doesn't exist
        RuntimeError: If S3 download fails
        tarfile.ReadError: If archive is corrupt
        ValueError: If db_type is not supported
    """
    if db_type not in DB_DIR_NAMES:
        raise ValueError(
            f"Unsupported db_type '{db_type}'. "
            f"Supported: {list(DB_DIR_NAMES.keys())}"
        )

    source = str(source)
    dest_dir = Path(dest_dir)
    db_dir_name = DB_DIR_NAMES[db_type]
    db_path = dest_dir / db_dir_name

    # Check if already restored (also check legacy path for ChromaDB)
    legacy_path = dest_dir / LEGACY_CHROMA_DIR if db_type == "chromadb" else None
    if not force:
        if db_path.exists():
            logger.info(
                f"Database already exists at {db_path}, "
                "skipping (use force=True to overwrite)"
            )
            return db_path
        if legacy_path and legacy_path.exists():
            logger.info(
                f"Legacy ChromaDB found at {legacy_path}, "
                "skipping (use force=True to overwrite)"
            )
            return legacy_path

    # Download from S3 if needed
    if source.startswith("s3://"):
        local_tar = _download_from_s3(source)
    else:
        local_tar = Path(source)
        if not local_tar.exists():
            raise FileNotFoundError(f"Snapshot not found: {local_tar}")

    # Clean existing if force
    if db_path.exists() and force:
        logger.info(f"Force mode: removing existing {db_path}")
        shutil.rmtree(db_path)
    if legacy_path and legacy_path.exists() and force:
        logger.info(f"Force mode: removing legacy {legacy_path}")
        shutil.rmtree(legacy_path)

    # Extract
    dest_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Extracting {local_tar} to {dest_dir}")

    with tarfile.open(local_tar, "r:gz") as tar:
        tar.extractall(path=dest_dir)

    # Clean up temp download
    if source.startswith("s3://"):
        local_tar.unlink()

    # Determine actual extracted path (handle legacy archives)
    if db_path.exists():
        logger.info(f"{db_type} database restored to {db_path}")
        return db_path
    elif legacy_path and legacy_path.exists():
        logger.info(f"{db_type} database restored to {legacy_path} (legacy)")
        return legacy_path
    else:
        # The archive may have a different top-level name; log warning
        logger.warning(
            f"Expected {db_dir_name} directory not found after extraction. "
            f"Check archive contents."
        )
        return db_path


def _download_from_s3(s3_uri: str) -> Path:
    """Download a file from S3 to a temp location.

    Args:
        s3_uri: S3 URI (s3://bucket/key)

    Returns:
        Path to downloaded temp file

    Raises:
        RuntimeError: If download fails
    """
    tmp = tempfile.mktemp(suffix=".tar.gz")
    logger.info(f"Downloading {s3_uri} to {tmp}")

    result = subprocess.run(
        ["aws", "s3", "cp", s3_uri, tmp],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"S3 download failed (exit {result.returncode}): {result.stderr}"
        )

    return Path(tmp)
