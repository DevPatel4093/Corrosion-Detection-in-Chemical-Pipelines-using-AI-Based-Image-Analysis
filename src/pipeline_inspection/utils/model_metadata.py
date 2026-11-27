"""Read model-run metadata shared by inference, evaluation, and explainability."""

from __future__ import annotations

import json
from pathlib import Path

from pipeline_inspection.data.dataset_preparation import DatasetConfig


def load_model_class_labels(model_path: Path, dataset_config: DatasetConfig) -> tuple[list[str], list[str]]:
    """Return saved source-label order and corresponding display labels."""
    labels_path = model_path.parent / "class_names.json"
    class_labels = (
        json.loads(labels_path.read_text(encoding="utf-8"))
        if labels_path.is_file()
        else list(dataset_config.class_mapping)
    )
    expected_labels = list(dataset_config.class_mapping)
    if class_labels != expected_labels:
        raise ValueError(
            "Model label order does not match configs/dataset.yaml. "
            f"Expected {expected_labels}; found {class_labels}."
        )
    return class_labels, [dataset_config.class_mapping[label] for label in class_labels]
