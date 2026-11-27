"""Reusable, read-only exploratory data analysis for image-classification datasets."""

from __future__ import annotations

from collections import Counter, defaultdict
import os
from pathlib import Path

# Keep Matplotlib's cache inside the project when user-profile directories are restricted.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[3] / "artifacts" / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from pipeline_inspection.data.dataset_preparation import DatasetConfig, ImageRecord, validate_dataset


def load_records(config: DatasetConfig) -> list[ImageRecord]:
    """Return readable image records or raise a concise dataset-validation error."""
    records, report = validate_dataset(config)
    if report["errors"]:
        preview = "; ".join(report["errors"][:3])
        raise ValueError(f"Dataset validation failed: {preview}")
    return records


def save_class_distribution(records: list[ImageRecord], config: DatasetConfig, output_path: Path) -> None:
    """Save a grouped train/test class-count chart."""
    counts = Counter((record.split, record.class_name) for record in records)
    classes = list(config.class_mapping.values())
    splits = list(config.expected_splits)
    positions = np.arange(len(classes))
    width = 0.78 / max(len(splits), 1)

    figure, axis = plt.subplots(figsize=(12, 6), constrained_layout=True)
    for index, split in enumerate(splits):
        offsets = positions - 0.39 + (index + 0.5) * width
        values = [counts[(split, class_name)] for class_name in classes]
        bars = axis.bar(offsets, values, width=width, label=split.title())
        axis.bar_label(bars, padding=2, fontsize=8)
    axis.set_xticks(positions, classes, rotation=25, ha="right")
    axis.set_ylabel("Number of images")
    axis.set_title("Class Distribution by Dataset Split")
    axis.legend(title="Split")
    axis.grid(axis="y", alpha=0.25)
    _save_figure(figure, output_path)


def save_sample_gallery(
    records: list[ImageRecord],
    config: DatasetConfig,
    output_path: Path,
    split: str,
    samples_per_class: int,
    seed: int,
) -> None:
    """Save a deterministic gallery of representative images from one split."""
    if split not in config.expected_splits:
        raise ValueError(f"Split must be one of: {', '.join(config.expected_splits)}")
    if samples_per_class < 1:
        raise ValueError("samples_per_class must be at least 1.")

    records_by_class: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        if record.split == split:
            records_by_class[record.class_name].append(record)

    class_names = list(config.class_mapping.values())
    figure, axes = plt.subplots(
        len(class_names), samples_per_class,
        figsize=(3.2 * samples_per_class, 2.8 * len(class_names)),
        squeeze=False,
        constrained_layout=True,
    )
    random_generator = np.random.default_rng(seed)
    for row, class_name in enumerate(class_names):
        candidates = records_by_class[class_name]
        selected_indices = random_generator.choice(
            len(candidates), size=min(samples_per_class, len(candidates)), replace=False
        ) if candidates else []
        for column, axis in enumerate(axes[row]):
            axis.axis("off")
            if column >= len(selected_indices):
                axis.set_title("No image", fontsize=9)
                continue
            record = candidates[int(selected_indices[column])]
            with Image.open(config.dataset_root / record.relative_path) as image:
                axis.imshow(image.convert("RGB"))
            if column == 0:
                axis.set_ylabel(class_name, fontsize=10, rotation=0, labelpad=52, va="center")
            axis.set_title(Path(record.relative_path).name, fontsize=7)
    figure.suptitle(f"Representative {split.title()} Images by Class", fontsize=15)
    _save_figure(figure, output_path)


def save_dimension_analysis(records: list[ImageRecord], output_path: Path) -> None:
    """Save dimension histograms and a width/height scatter plot."""
    widths = np.array([record.width for record in records])
    heights = np.array([record.height for record in records])
    aspect_ratios = widths / heights

    figure, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    axes[0].hist(widths, bins="auto", color="#2a9d8f", edgecolor="white")
    axes[0].set_title("Image Width Distribution")
    axes[0].set_xlabel("Width (pixels)")
    axes[0].set_ylabel("Images")

    axes[1].hist(heights, bins="auto", color="#e76f51", edgecolor="white")
    axes[1].set_title("Image Height Distribution")
    axes[1].set_xlabel("Height (pixels)")
    axes[1].set_ylabel("Images")

    scatter = axes[2].scatter(widths, heights, c=aspect_ratios, cmap="viridis", alpha=0.35, s=10)
    axes[2].set_title("Width and Height Relationship")
    axes[2].set_xlabel("Width (pixels)")
    axes[2].set_ylabel("Height (pixels)")
    figure.colorbar(scatter, ax=axes[2], label="Aspect ratio (width / height)")
    _save_figure(figure, output_path)


def calculate_image_statistics(records: list[ImageRecord], config: DatasetConfig) -> list[dict[str, object]]:
    """Calculate per-image brightness and contrast without modifying image pixels."""
    statistics: list[dict[str, object]] = []
    for record in records:
        image_path = config.dataset_root / record.relative_path
        with Image.open(image_path) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
        grayscale = pixels.mean(axis=2)
        statistics.append(
            {
                "split": record.split,
                "class_name": record.class_name,
                "brightness": float(grayscale.mean()),
                "contrast": float(grayscale.std()),
            }
        )
    return statistics


def save_image_statistics(
    statistics: list[dict[str, object]], config: DatasetConfig, output_path: Path
) -> None:
    """Save brightness and contrast distributions grouped by target class."""
    classes = list(config.class_mapping.values())
    brightness = [
        [row["brightness"] for row in statistics if row["class_name"] == class_name]
        for class_name in classes
    ]
    contrast = [
        [row["contrast"] for row in statistics if row["class_name"] == class_name]
        for class_name in classes
    ]
    figure, axes = plt.subplots(2, 1, figsize=(12, 10), constrained_layout=True)
    for axis, values, title, label in (
        (axes[0], brightness, "Brightness Distribution by Class", "Mean grayscale intensity (0-255)"),
        (axes[1], contrast, "Contrast Distribution by Class", "Grayscale standard deviation"),
    ):
        boxplot = axis.boxplot(values, tick_labels=classes, patch_artist=True, showfliers=False)
        for patch in boxplot["boxes"]:
            patch.set_facecolor("#457b9d")
            patch.set_alpha(0.7)
        axis.set_title(title)
        axis.set_ylabel(label)
        axis.tick_params(axis="x", rotation=25)
        axis.grid(axis="y", alpha=0.25)
    _save_figure(figure, output_path)


def _save_figure(figure: plt.Figure, output_path: Path) -> None:
    """Persist a high-resolution report figure and release matplotlib resources."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
