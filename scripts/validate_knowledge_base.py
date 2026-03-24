#!/usr/bin/env python3
"""Validate Knowledge Base: test loaders against actual documents.

Loads every document in data/raw/ with the appropriate loader (PDF/HTML),
parses sidecar metadata, and reports statistics and errors.

Usage:
    python scripts/validate_knowledge_base.py

    # Validate only the small test dataset:
    python scripts/validate_knowledge_base.py --path data/raw/small
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag_experiments.loaders.pdf_loader import PDFLoader  # noqa: E402
from rag_experiments.loaders.html_loader import HTMLLoader  # noqa: E402
from rag_experiments.metadata import SidecarMetadata  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def validate_knowledge_base(data_dir: Path) -> dict:
    """Validate all documents in data_dir with loaders.

    Args:
        data_dir: Root directory containing raw documents

    Returns:
        Summary dict with counts and errors
    """
    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        sys.exit(1)

    pdf_loader = PDFLoader()
    html_loader = HTMLLoader()

    summary = {
        "pdfs_loaded": 0,
        "pdfs_failed": 0,
        "htmls_loaded": 0,
        "htmls_failed": 0,
        "sidecars_valid": 0,
        "sidecars_invalid": 0,
        "sidecars_missing": 0,
        "total_characters": 0,
        "total_pages": 0,
        "errors": [],
    }

    # Find all PDF and HTML files
    doc_files = sorted(
        f for f in data_dir.rglob("*")
        if f.is_file()
        and f.suffix.lower() in (".pdf", ".html", ".htm")
        and not f.name.endswith(".meta.json")
    )

    if not doc_files:
        logger.warning(f"No documents found in {data_dir}")
        return summary

    logger.info(f"Found {len(doc_files)} documents in {data_dir}")

    for doc_path in doc_files:
        rel_path = doc_path.relative_to(data_dir)
        suffix = doc_path.suffix.lower()

        # Load document
        try:
            if suffix == ".pdf":
                result = pdf_loader.load(doc_path)
                summary["pdfs_loaded"] += 1
            else:
                result = html_loader.load(doc_path)
                summary["htmls_loaded"] += 1

            chars = result.get("metadata", {}).get("characters", 0)
            pages = result.get("metadata", {}).get("pages", 0) or 0
            summary["total_characters"] += chars
            summary["total_pages"] += pages

        except Exception as e:
            error_msg = f"Failed to load {rel_path}: {e}"
            logger.error(error_msg)
            summary["errors"].append(error_msg)
            if suffix == ".pdf":
                summary["pdfs_failed"] += 1
            else:
                summary["htmls_failed"] += 1
            continue

        # Check sidecar
        sidecar_path = Path(str(doc_path) + ".meta.json")
        if sidecar_path.exists():
            try:
                with open(sidecar_path) as f:
                    data = json.load(f)
                SidecarMetadata(**data)
                summary["sidecars_valid"] += 1
            except Exception as e:
                error_msg = f"Invalid sidecar {sidecar_path.name}: {e}"
                logger.warning(error_msg)
                summary["errors"].append(error_msg)
                summary["sidecars_invalid"] += 1
        else:
            summary["sidecars_missing"] += 1
            logger.debug(f"No sidecar for {rel_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Validate Knowledge Base documents"
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Data directory to validate (default: {DEFAULT_DATA_DIR})",
    )
    args = parser.parse_args()

    data_dir = args.path
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    logger.info(f"Validating: {data_dir}")
    summary = validate_knowledge_base(data_dir)

    # Print report
    total_docs = (
        summary["pdfs_loaded"] + summary["pdfs_failed"]
        + summary["htmls_loaded"] + summary["htmls_failed"]
    )
    total_ok = summary["pdfs_loaded"] + summary["htmls_loaded"]

    print("\n=== Knowledge Base Validation Report ===")
    print(f"Documents: {total_ok}/{total_docs} loaded successfully")
    pdf_fail = f", {summary['pdfs_failed']} FAILED" if summary['pdfs_failed'] else ""
    html_fail = f", {summary['htmls_failed']} FAILED" if summary['htmls_failed'] else ""
    print(f"  PDFs:  {summary['pdfs_loaded']} OK{pdf_fail}")
    print(f"  HTML:  {summary['htmls_loaded']} OK{html_fail}")
    print(f"Content: {summary['total_characters']:,} characters, "
          f"{summary['total_pages']:,} pages")
    print(
        f"Sidecars: {summary['sidecars_valid']} valid, "
        f"{summary['sidecars_missing']} missing, "
        f"{summary['sidecars_invalid']} invalid"
    )

    if summary["errors"]:
        print(f"\nErrors ({len(summary['errors'])}):")
        for err in summary["errors"]:
            print(f"  - {err}")
        sys.exit(1)
    else:
        print("\nAll documents validated successfully.")


if __name__ == "__main__":
    main()
