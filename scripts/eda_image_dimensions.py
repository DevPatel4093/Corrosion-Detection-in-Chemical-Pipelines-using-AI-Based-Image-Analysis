"""Save report-ready image dimension distributions and a size scatter plot."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline_inspection.data.eda import load_records, save_dimension_analysis
from pipeline_inspection.data.dataset_preparation import load_dataset_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts" / "plots" / "eda" / "image_dimensions.png")
    args = parser.parse_args()
    config = load_dataset_config(args.config)
    save_dimension_analysis(load_records(config), args.output)
    print(f"Saved image dimension analysis: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
