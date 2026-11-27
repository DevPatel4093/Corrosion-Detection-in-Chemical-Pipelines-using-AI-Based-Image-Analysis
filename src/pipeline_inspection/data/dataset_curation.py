"""Safe, reusable utilities for curation of class-folder image datasets."""

from __future__ import annotations

import json
import re
import shutil
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from pipeline_inspection.data.dataset_preparation import DatasetConfig, iter_image_paths


@dataclass(frozen=True)
class FileOperation:
    """One planned filesystem operation, suitable for dry-run review."""

    source: Path
    destination: Path


def class_directory_name(class_name: str) -> str:
    """Convert a display label into a portable, stable directory name."""
    return re.sub(r"[^a-z0-9]+", "_", class_name.lower()).strip("_")


def plan_moves(source: Path, destination: Path, extensions: Iterable[str]) -> list[FileOperation]:
    """Plan a structure-preserving move without touching either directory."""
    source = source.resolve()
    destination = destination.resolve()
    if not source.is_dir():
        raise ValueError(f"Source directory does not exist: {source}")
    if destination == source or source in destination.parents:
        raise ValueError("Destination must not be the source directory or a child of it.")

    operations = [
        FileOperation(path, destination / path.relative_to(source))
        for path in iter_image_paths(source, extensions)
    ]
    _ensure_unique_destinations(operations)
    return operations


def plan_renames(root: Path, extensions: Iterable[str]) -> list[FileOperation]:
    """Plan deterministic names of the form split_class_000001.ext for all images."""
    root = root.resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset root does not exist: {root}")

    operations: list[FileOperation] = []
    for split_directory in sorted(path for path in root.iterdir() if path.is_dir()):
        for class_directory in sorted(path for path in split_directory.iterdir() if path.is_dir()):
            images = list(iter_image_paths(class_directory, extensions))
            prefix = f"{split_directory.name}_{class_directory_name(class_directory.name)}"
            for index, image_path in enumerate(images, start=1):
                destination = image_path.with_name(f"{prefix}_{index:06d}{image_path.suffix.lower()}")
                if image_path != destination:
                    operations.append(FileOperation(image_path, destination))
    _ensure_unique_destinations(operations)
    return operations


def plan_class_organization(
    config: DatasetConfig, destination_root: Path
) -> list[FileOperation]:
    """Plan a normalized split/class copy or move from the configured raw dataset."""
    destination_root = destination_root.resolve()
    operations: list[FileOperation] = []
    for split in config.expected_splits:
        for source_class, display_name in config.class_mapping.items():
            source_directory = config.dataset_root / split / source_class
            if not source_directory.is_dir():
                continue
            class_directory = destination_root / split / class_directory_name(display_name)
            for source_path in iter_image_paths(source_directory, config.allowed_extensions):
                operations.append(FileOperation(source_path, class_directory / source_path.name))
    _ensure_unique_destinations(operations)
    return operations


def _ensure_unique_destinations(operations: Iterable[FileOperation]) -> None:
    """Fail early instead of silently overwriting an image."""
    destinations = [operation.destination for operation in operations]
    duplicates = [path for path, count in Counter(destinations).items() if count > 1]
    if duplicates:
        raise ValueError(f"Multiple files would use the same destination: {duplicates[0]}")


def execute_operations(operations: Iterable[FileOperation], mode: str) -> None:
    """Execute reviewed operations using copy or move, never overwriting a file."""
    if mode not in {"copy", "move", "rename"}:
        raise ValueError("Mode must be 'copy', 'move', or 'rename'.")

    operation_list = list(operations)
    source_paths = {operation.source.resolve() for operation in operation_list}
    for operation in operation_list:
        if operation.destination.exists() and operation.destination.resolve() not in source_paths:
            raise FileExistsError(f"Destination already exists: {operation.destination}")

    if mode == "rename":
        # Staging prevents a rename from colliding with another source filename.
        staged: list[tuple[Path, Path]] = []
        for operation in operation_list:
            temporary_path = operation.source.with_name(f".curation_{uuid.uuid4().hex}{operation.source.suffix}")
            operation.source.rename(temporary_path)
            staged.append((temporary_path, operation.destination))
        for temporary_path, destination in staged:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.rename(destination)
        return

    for operation in operation_list:
        operation.destination.parent.mkdir(parents=True, exist_ok=True)
        if mode == "copy":
            shutil.copy2(operation.source, operation.destination)
        else:
            shutil.move(str(operation.source), str(operation.destination))


def summarize_class_balance(config: DatasetConfig) -> dict[str, object]:
    """Count supported images by configured split and canonical class label."""
    split_counts: dict[str, dict[str, int]] = {}
    for split in config.expected_splits:
        class_counts: dict[str, int] = {}
        for source_class, display_name in config.class_mapping.items():
            class_directory = config.dataset_root / split / source_class
            class_counts[display_name] = (
                len(list(iter_image_paths(class_directory, config.allowed_extensions)))
                if class_directory.is_dir()
                else 0
            )
        split_counts[split] = class_counts

    all_counts = [count for counts in split_counts.values() for count in counts.values()]
    nonzero_counts = [count for count in all_counts if count > 0]
    return {
        "dataset_root": str(config.dataset_root),
        "splits": split_counts,
        "total_images": sum(all_counts),
        "minimum_class_count": min(all_counts, default=0),
        "maximum_class_count": max(all_counts, default=0),
        "imbalance_ratio": round(max(all_counts) / min(nonzero_counts), 4) if nonzero_counts else None,
        "empty_classes": [
            f"{split}/{class_name}"
            for split, counts in split_counts.items()
            for class_name, count in counts.items()
            if count == 0
        ],
    }


def write_balance_report(report: dict[str, object], output_path: Path) -> None:
    """Write the balance audit in JSON so later phases can compare curation runs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
