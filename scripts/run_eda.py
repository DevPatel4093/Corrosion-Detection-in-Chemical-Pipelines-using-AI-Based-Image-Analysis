"""Generate every Phase 4 report figure in one read-only command."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline_inspection.data.eda import (
    calculate_image_statistics,
    load_records,
    save_class_distribution,
    save_dimension_analysis,
    save_image_statistics,
    save_sample_gallery,
)
from pipeline_inspection.data.dataset_preparation import load_dataset_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "plots" / "eda")
    parser.add_argument("--samples-per-class", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = load_dataset_config(args.config)
    records = load_records(config)
    save_class_distribution(records, config, args.output_dir / "class_distribution.png")
    save_sample_gallery(records, config, args.output_dir / "sample_images.png", "train", args.samples_per_class, args.seed)
    save_dimension_analysis(records, args.output_dir / "image_dimensions.png")
    save_image_statistics(calculate_image_statistics(records, config), config, args.output_dir / "image_statistics.png")
    print(f"Saved all EDA figures to: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
