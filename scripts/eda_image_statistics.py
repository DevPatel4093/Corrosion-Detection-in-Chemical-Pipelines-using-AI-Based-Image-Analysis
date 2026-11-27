"""Save report-ready brightness and contrast distributions by class."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline_inspection.data.eda import calculate_image_statistics, load_records, save_image_statistics
from pipeline_inspection.data.dataset_preparation import load_dataset_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts" / "plots" / "eda" / "image_statistics.png")
    args = parser.parse_args()
    config = load_dataset_config(args.config)
    records = load_records(config)
    save_image_statistics(calculate_image_statistics(records, config), config, args.output)
    print(f"Saved image statistics: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
