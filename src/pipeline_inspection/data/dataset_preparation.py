"""Read-only utilities for inspecting and validating class-folder image datasets."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml
from PIL import Image, UnidentifiedImageError


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration required to inspect a dataset without altering it."""

    dataset_root: Path
    expected_splits: tuple[str, ...]
    class_mapping: dict[str, str]
    allowed_extensions: frozenset[str]
    minimum_width: int
    minimum_height: int


@dataclass(frozen=True)
class ImageRecord:
    """Metadata captured for one readable image."""

    split: str
    source_class: str
    class_name: str
    relative_path: str
    extension: str
    width: int
    height: int
    color_mode: str
    file_size_bytes: int
    sha256: str | None = None


def load_dataset_config(config_path: Path) -> DatasetConfig:
    """Load dataset settings, resolving the source path from the YAML location."""
    with config_path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)

    if not isinstance(raw_config, dict):
        raise ValueError("Dataset configuration must contain a YAML mapping.")

    dataset_root = (config_path.parent / raw_config["dataset_root"]).resolve()
    return DatasetConfig(
        dataset_root=dataset_root,
        expected_splits=tuple(raw_config["expected_splits"]),
        class_mapping=dict(raw_config["class_mapping"]),
        allowed_extensions=frozenset(
            extension.lower() for extension in raw_config["allowed_extensions"]
        ),
        minimum_width=int(raw_config["minimum_width"]),
        minimum_height=int(raw_config["minimum_height"]),
    )


def iter_image_paths(directory: Path, allowed_extensions: Iterable[str]) -> Iterable[Path]:
    """Yield supported image files in deterministic order."""
    allowed = {extension.lower() for extension in allowed_extensions}
    yield from (
        path
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.suffix.lower() in allowed
    )


def _file_sha256(image_path: Path) -> str:
    """Return a SHA-256 checksum while keeping memory use bounded."""
    digest = hashlib.sha256()
    with image_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image(
    image_path: Path,
    dataset_root: Path,
    split: str,
    source_class: str,
    class_name: str,
    include_hash: bool,
) -> ImageRecord:
    """Verify an image can be decoded and return its immutable metadata."""
    with Image.open(image_path) as image:
        image.verify()

    # Re-open after verify because Pillow invalidates the first image object.
    with Image.open(image_path) as image:
        width, height = image.size
        color_mode = image.mode

    return ImageRecord(
        split=split,
        source_class=source_class,
        class_name=class_name,
        relative_path=image_path.relative_to(dataset_root).as_posix(),
        extension=image_path.suffix.lower(),
        width=width,
        height=height,
        color_mode=color_mode,
        file_size_bytes=image_path.stat().st_size,
        sha256=_file_sha256(image_path) if include_hash else None,
    )


def validate_dataset(config: DatasetConfig, include_hash: bool = False) -> tuple[list[ImageRecord], dict[str, Any]]:
    """Validate the expected class-folder dataset and return records plus a report.

    The function is read-only: it never moves, renames, resizes, or augments images.
    """
    errors: list[str] = []
    warnings: list[str] = []
    records: list[ImageRecord] = []

    if not config.dataset_root.is_dir():
        return [], {
            "dataset_root": str(config.dataset_root),
            "is_valid": False,
            "errors": ["Dataset root does not exist or is not a directory."],
            "warnings": [],
            "summary": {},
        }

    expected_classes = set(config.class_mapping)
    for split in config.expected_splits:
        split_directory = config.dataset_root / split
        if not split_directory.is_dir():
            errors.append(f"Missing expected split directory: {split}")
            continue

        actual_classes = {path.name for path in split_directory.iterdir() if path.is_dir()}
        missing_classes = expected_classes - actual_classes
        unexpected_classes = actual_classes - expected_classes
        errors.extend(f"{split}: missing class directory '{name}'" for name in sorted(missing_classes))
        warnings.extend(f"{split}: unexpected class directory '{name}'" for name in sorted(unexpected_classes))

        for source_class in sorted(actual_classes & expected_classes):
            class_directory = split_directory / source_class
            image_paths = list(iter_image_paths(class_directory, config.allowed_extensions))
            if not image_paths:
                errors.append(f"{split}/{source_class}: no supported images found")

            unsupported_files = [
                path for path in class_directory.rglob("*")
                if path.is_file() and path.suffix.lower() not in config.allowed_extensions
            ]
            warnings.extend(
                f"{path.relative_to(config.dataset_root).as_posix()}: unsupported extension"
                for path in sorted(unsupported_files)
            )

            for image_path in image_paths:
                try:
                    record = inspect_image(
                        image_path=image_path,
                        dataset_root=config.dataset_root,
                        split=split,
                        source_class=source_class,
                        class_name=config.class_mapping[source_class],
                        include_hash=include_hash,
                    )
                    if record.width < config.minimum_width or record.height < config.minimum_height:
                        errors.append(
                            f"{record.relative_path}: image is smaller than "
                            f"{config.minimum_width}x{config.minimum_height}"
                        )
                    records.append(record)
                except (OSError, UnidentifiedImageError, ValueError) as error:
                    errors.append(f"{image_path.relative_to(config.dataset_root).as_posix()}: {error}")

    hashes = Counter(record.sha256 for record in records if record.sha256)
    duplicate_groups = sum(1 for count in hashes.values() if count > 1)
    if duplicate_groups:
        warnings.append(f"Detected {duplicate_groups} groups of byte-identical images.")

    class_counts = Counter((record.split, record.class_name) for record in records)
    return records, {
        "dataset_root": str(config.dataset_root),
        "is_valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "summary": {
            "image_count": len(records),
            "class_counts": {
                split: {
                    class_name: class_counts[(split, class_name)]
                    for class_name in config.class_mapping.values()
                }
                for split in config.expected_splits
            },
            "duplicate_hash_groups": duplicate_groups if include_hash else None,
        },
    }


def write_manifest(records: list[ImageRecord], output_path: Path) -> None:
    """Write a portable CSV manifest for later reproducible input pipelines."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(ImageRecord.__dataclass_fields__)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)


def write_json_report(report: dict[str, Any], output_path: Path) -> None:
    """Persist validation results as readable JSON for auditability."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
