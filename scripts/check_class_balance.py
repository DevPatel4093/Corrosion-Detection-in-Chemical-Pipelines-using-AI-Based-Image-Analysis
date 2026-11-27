"""Report class counts and flag splits that exceed an imbalance threshold."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline_inspection.data.dataset_curation import summarize_class_balance, write_balance_report
from pipeline_inspection.data.dataset_preparation import load_dataset_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--max-ratio", type=float, default=2.0, help="Maximum accepted largest/smallest class ratio.")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "data" / "interim" / "class_balance.json"
    )
    args = parser.parse_args()

    report = summarize_class_balance(load_dataset_config(args.config))
    write_balance_report(report, args.output)
    for split, counts in report["splits"].items():
        print(f"\n{split.title()} split")
        for class_name, count in counts.items():
            print(f"  {class_name:<14} {count:>6}")
    print(f"\nOverall imbalance ratio: {report['imbalance_ratio']}")
    print(f"Report: {args.output}")
    if report["empty_classes"]:
        print("Empty classes: " + ", ".join(report["empty_classes"]))
        return 1
    if report["imbalance_ratio"] and report["imbalance_ratio"] > args.max_ratio:
        print(f"Warning: ratio exceeds configured maximum of {args.max_ratio}.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
