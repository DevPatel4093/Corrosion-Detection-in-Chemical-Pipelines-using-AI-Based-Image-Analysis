"""Save a deterministic, representative sample-image gallery for the report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline_inspection.data.eda import load_records, save_sample_gallery
from pipeline_inspection.data.dataset_preparation import load_dataset_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--split", default="train", help="Dataset split to sample.")
    parser.add_argument("--samples-per-class", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42, help="Fixed seed for reproducible samples.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts" / "plots" / "eda" / "sample_images.png")
    args = parser.parse_args()
    config = load_dataset_config(args.config)
    save_sample_gallery(load_records(config), config, args.output, args.split, args.samples_per_class, args.seed)
    print(f"Saved sample gallery: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
