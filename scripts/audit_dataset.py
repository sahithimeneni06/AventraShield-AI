#!/usr/bin/env python
"""
Aventra Shield - Dataset Audit CLI Entrypoint
Usage:
    python scripts/audit_dataset.py [--input-path PATH] [--output-manifest PATH] [--output-report PATH]
"""

import sys
import argparse
from pathlib import Path

# Add backend to path for imports
ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "geneda-ai" / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from geneda.profiling.financial_audit import (
    audit_financial_dataset,
    audit_collection,
    save_manifest,
    generate_markdown_report,
)


def main():
    parser = argparse.ArgumentParser(description="Aventra Shield Financial Dataset Audit CLI")
    parser.add_argument(
        "--input-path",
        type=str,
        default=str(ROOT_DIR / "geneda-ai" / "training_corpus" / "raw" / "AAPL.csv"),
        help="Path to a single CSV dataset or a directory containing CSV files.",
    )
    parser.add_argument(
        "--output-manifest",
        type=str,
        default=str(ROOT_DIR / "geneda-ai" / "training_corpus" / "manifests" / "dataset_manifest.json"),
        help="Destination path for the JSON manifest.",
    )
    parser.add_argument(
        "--output-report",
        type=str,
        default=str(ROOT_DIR / "geneda-ai" / "training_corpus" / "reports" / "dataset_audit.md"),
        help="Destination path for the Markdown audit report.",
    )

    args = parser.parse_args()
    input_path = Path(args.input_path).resolve()
    manifest_path = Path(args.output_manifest).resolve()
    report_path = Path(args.output_report).resolve()

    print(f"[*] Starting Dataset Audit for: {input_path}")

    if input_path.is_dir():
        csv_files = sorted(list(input_path.glob("*.csv")))
        if not csv_files:
            print(f"[!] Error: No CSV files found in directory {input_path}")
            sys.exit(1)
        print(f"[*] Found {len(csv_files)} CSV files to audit.")
        audit_results = audit_collection(csv_files)
    elif input_path.is_file():
        audit_results = audit_financial_dataset(input_path)
    else:
        print(f"[!] Error: Input path does not exist: {input_path}")
        sys.exit(1)

    # Save manifest and report
    save_manifest(audit_results, manifest_path)
    print(f"[+] Manifest generated at: {manifest_path}")

    generate_markdown_report(audit_results, report_path)
    print(f"[+] Human-readable report generated at: {report_path}")

    print("[*] Dataset audit completed successfully.")


if __name__ == "__main__":
    main()
