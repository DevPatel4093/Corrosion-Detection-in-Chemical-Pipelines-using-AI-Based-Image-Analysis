"""Move supported images while preserving their relative directory structure."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline_inspection.data.dataset_curation import execute_operations, plan_moves


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Existing directory containing images.")
    parser.add_argument("destination", type=Path, help="New parent directory for moved images.")
    parser.add_argument("--execute", action="store_true", help="Perform the move after reviewing the dry run.")
    args = parser.parse_args()

    operations = plan_moves(args.source, args.destination, {".jpg", ".jpeg", ".png"})
    print(f"Planned moves: {len(operations)}")
    for operation in operations[:10]:
        print(f"  {operation.source} -> {operation.destination}")
    if len(operations) > 10:
        print("  ...")
    if not args.execute:
        print("Dry run only. Re-run with --execute to move files.")
        return 0
    execute_operations(operations, mode="move")
    print("Move completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
