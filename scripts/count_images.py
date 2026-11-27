"""Print image counts by split and canonical defect class."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline_inspection.data.dataset_preparation import load_dataset_config, validate_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "dataset.yaml",
        help="Path to the dataset YAML configuration.",
    )
    args = parser.parse_args()

    _, report = validate_dataset(load_dataset_config(args.config))
    print(f"Dataset root: {report['dataset_root']}")
    for split, counts in report["summary"].get("class_counts", {}).items():
        print(f"\n{split.title()} split")
        for class_name, count in counts.items():
            print(f"  {class_name:<14} {count:>6}")
        print(f"  {'Total':<14} {sum(counts.values()):>6}")
    return 0 if report["is_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
