#!/usr/bin/env python3
"""Copy Knowledge Base documents from reference repo.

Copies raw documents and .meta.json sidecar files from
my-eks-cluster into this project's data/raw/ directory.
Validates sidecar metadata against SidecarMetadata schema.

Usage:
    python scripts/setup_knowledge_base.py

    # Custom source path:
    python scripts/setup_knowledge_base.py --source /path/to/my-eks-cluster/data/raw

    # Dry run (show what would be copied):
    python scripts/setup_knowledge_base.py --dry-run
"""

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag_experiments.metadata import SidecarMetadata  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_SOURCE = Path.home() / "projects" / "my-eks-cluster" / "data" / "raw"
PROJECT_ROOT = Path(__file__).parent.parent
TARGET_DIR = PROJECT_ROOT / "data" / "raw"

# Subdirectories to copy
COPY_DIRS = ["aws", "small"]


def validate_sidecar(path: Path) -> bool:
    """Validate a .meta.json file against SidecarMetadata schema."""
    try:
        with open(path) as f:
            data = json.load(f)
        SidecarMetadata(**data)
        return True
    except Exception as e:
        logger.warning(f"Invalid sidecar {path.name}: {e}")
        return False


def copy_knowledge_base(
    source: Path,
    target: Path,
    dry_run: bool = False,
) -> dict:
    """Copy documents from source to target directory.

    Args:
        source: Source data/raw/ directory (reference repo)
        target: Target data/raw/ directory (this project)
        dry_run: If True, only report what would be copied

    Returns:
        Summary dict with counts
    """
    if not source.exists():
        logger.error(f"Source directory not found: {source}")
        sys.exit(1)

    summary = {
        "pdfs": 0,
        "htmls": 0,
        "sidecars_total": 0,
        "sidecars_valid": 0,
        "sidecars_invalid": 0,
        "other_files": 0,
        "dirs_created": 0,
    }

    for subdir_name in COPY_DIRS:
        src_subdir = source / subdir_name
        if not src_subdir.exists():
            logger.warning(f"Source subdirectory not found: {src_subdir}")
            continue

        # Walk source directory
        for src_file in sorted(src_subdir.rglob("*")):
            if src_file.is_dir():
                continue

            rel_path = src_file.relative_to(source)
            tgt_file = target / rel_path

            suffix = src_file.suffix.lower()

            # Classify file
            if src_file.name.endswith(".meta.json"):
                summary["sidecars_total"] += 1
                if validate_sidecar(src_file):
                    summary["sidecars_valid"] += 1
                else:
                    summary["sidecars_invalid"] += 1
            elif suffix == ".pdf":
                summary["pdfs"] += 1
            elif suffix in (".html", ".htm"):
                summary["htmls"] += 1
            else:
                summary["other_files"] += 1

            if dry_run:
                logger.info(f"[DRY RUN] {rel_path}")
                continue

            # Create parent directory
            if not tgt_file.parent.exists():
                tgt_file.parent.mkdir(parents=True, exist_ok=True)
                summary["dirs_created"] += 1

            # Copy file
            shutil.copy2(src_file, tgt_file)

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Copy Knowledge Base from reference repo"
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help=f"Source data/raw/ directory (default: {DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be copied without copying",
    )
    args = parser.parse_args()

    logger.info(f"Source: {args.source}")
    logger.info(f"Target: {TARGET_DIR}")

    if args.dry_run:
        logger.info("=== DRY RUN MODE ===")

    summary = copy_knowledge_base(
        source=args.source,
        target=TARGET_DIR,
        dry_run=args.dry_run,
    )

    # Print summary
    total_docs = summary["pdfs"] + summary["htmls"]
    print(f"\n{'=== Summary ===' if not args.dry_run else '=== Dry Run Summary ==='}")
    print(f"Documents: {total_docs} ({summary['pdfs']} PDF, {summary['htmls']} HTML)")
    print(
        f"Sidecars:  {summary['sidecars_total']} "
        f"({summary['sidecars_valid']} valid, "
        f"{summary['sidecars_invalid']} invalid)"
    )
    if summary["other_files"]:
        print(f"Other:     {summary['other_files']}")

    if summary["sidecars_invalid"] > 0:
        logger.warning(
            f"{summary['sidecars_invalid']} sidecar files failed validation"
        )


if __name__ == "__main__":
    main()
