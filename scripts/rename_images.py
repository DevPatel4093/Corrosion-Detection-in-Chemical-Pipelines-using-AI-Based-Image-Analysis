"""Rename dataset images deterministically without changing their directories."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline_inspection.data.dataset_curation import execute_operations, plan_renames
from pipeline_inspection.data.dataset_preparation import load_dataset_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument(
        "--root", type=Path, help="Dataset root to rename. Defaults to dataset_root in the configuration."
    )
    parser.add_argument("--execute", action="store_true", help="Perform the renames after reviewing the dry run.")
    args = parser.parse_args()

    config = load_dataset_config(args.config)
    operations = plan_renames(args.root or config.dataset_root, config.allowed_extensions)
    print(f"Planned renames: {len(operations)}")
    for operation in operations[:10]:
        print(f"  {operation.source.name} -> {operation.destination.name}")
    if len(operations) > 10:
        print("  ...")
    if not args.execute:
        print("Dry run only. Re-run with --execute to rename files.")
        return 0
    execute_operations(operations, mode="rename")
    print("Rename completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
