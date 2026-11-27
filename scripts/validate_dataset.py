"""Validate image readability, structure, and metadata; write an audit manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline_inspection.data.dataset_preparation import (
    load_dataset_config,
    validate_dataset,
    write_json_report,
    write_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "interim",
        help="Directory for the read-only validation manifest and report.",
    )
    parser.add_argument(
        "--hash-files",
        action="store_true",
        help="Calculate SHA-256 hashes to flag byte-identical images; slower for large datasets.",
    )
    args = parser.parse_args()

    records, report = validate_dataset(load_dataset_config(args.config), include_hash=args.hash_files)
    write_manifest(records, args.output_dir / "dataset_manifest.csv")
    write_json_report(report, args.output_dir / "validation_report.json")
    print(f"Validated {len(records)} readable images.")
    print(f"Report: {args.output_dir / 'validation_report.json'}")
    print(f"Manifest: {args.output_dir / 'dataset_manifest.csv'}")
    if report["errors"]:
        print(f"Validation failed with {len(report['errors'])} error(s).")
    elif report["warnings"]:
        print(f"Validation passed with {len(report['warnings'])} warning(s).")
    else:
        print("Validation passed with no warnings.")
    return 0 if report["is_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
