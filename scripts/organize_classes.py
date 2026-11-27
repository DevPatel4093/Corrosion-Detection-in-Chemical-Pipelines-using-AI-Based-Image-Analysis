"""Create a normalized copy or move of the configured class-folder dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline_inspection.data.dataset_curation import execute_operations, plan_class_organization
from pipeline_inspection.data.dataset_preparation import load_dataset_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument(
        "--destination",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "curated",
        help="Destination for normalized split/class directories.",
    )
    parser.add_argument("--mode", choices=("copy", "move"), default="copy")
    parser.add_argument("--execute", action="store_true", help="Perform the planned operation.")
    args = parser.parse_args()

    operations = plan_class_organization(load_dataset_config(args.config), args.destination)
    print(f"Planned {args.mode} operations: {len(operations)}")
    for operation in operations[:10]:
        print(f"  {operation.source} -> {operation.destination}")
    if len(operations) > 10:
        print("  ...")
    if not args.execute:
        print("Dry run only. Re-run with --execute after reviewing the plan.")
        return 0
    execute_operations(operations, mode=args.mode)
    print(f"Class organization completed using {args.mode} mode.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
