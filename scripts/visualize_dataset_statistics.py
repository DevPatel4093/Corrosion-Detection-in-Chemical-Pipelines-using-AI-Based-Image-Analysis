"""Create a class-distribution chart and image-dimension plots from the dataset."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline_inspection.data.dataset_preparation import load_dataset_config, validate_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "plots"
    )
    args = parser.parse_args()

    records, report = validate_dataset(load_dataset_config(args.config))
    if not records:
        print("No readable images were found; no chart was created.")
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    class_names = list(load_dataset_config(args.config).class_mapping.values())
    splits = list(load_dataset_config(args.config).expected_splits)
    counts = Counter((record.split, record.class_name) for record in records)

    figure, axes = plt.subplots(1, 2, figsize=(16, 6), constrained_layout=True)
    x_positions = range(len(class_names))
    bar_width = 0.8 / len(splits)
    for index, split in enumerate(splits):
        offsets = [position - 0.4 + (index + 0.5) * bar_width for position in x_positions]
        axes[0].bar(offsets, [counts[(split, name)] for name in class_names], bar_width, label=split.title())
    axes[0].set_xticks(list(x_positions), class_names, rotation=30, ha="right")
    axes[0].set_ylabel("Image count")
    axes[0].set_title("Class distribution by split")
    axes[0].legend()

    axes[1].scatter([record.width for record in records], [record.height for record in records], alpha=0.35, s=12)
    axes[1].set_xlabel("Width (pixels)")
    axes[1].set_ylabel("Height (pixels)")
    axes[1].set_title("Image dimensions")

    output_path = args.output_dir / "dataset_statistics.png"
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved dataset statistics chart: {output_path}")
    return 0 if report["is_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
