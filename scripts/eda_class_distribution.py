"""Save the report-ready distribution of images across classes and splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline_inspection.data.eda import load_records, save_class_distribution
from pipeline_inspection.data.dataset_preparation import load_dataset_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts" / "plots" / "eda" / "class_distribution.png")
    args = parser.parse_args()
    config = load_dataset_config(args.config)
    save_class_distribution(load_records(config), config, args.output)
    print(f"Saved class distribution: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
