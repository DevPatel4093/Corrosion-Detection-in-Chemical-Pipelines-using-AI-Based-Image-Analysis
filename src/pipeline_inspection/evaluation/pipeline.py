"""Held-out test-set evaluation and report generation for Keras classifiers."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
import os
from pathlib import Path

# Keep Matplotlib's cache inside the project when user-profile directories are restricted.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[3] / "artifacts" / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from pipeline_inspection.data.dataset_preparation import DatasetConfig, ImageRecord, validate_dataset
from pipeline_inspection.utils.model_metadata import load_model_class_labels


@dataclass(frozen=True)
class EvaluationResult:
    """Numerical outputs needed for report files and visualizations."""

    y_true: np.ndarray
    y_pred: np.ndarray
    probabilities: np.ndarray
    records: list[ImageRecord]
    class_labels: list[str]
    class_names: list[str]
    dataset_root: Path


def create_test_dataset(
    dataset_config: DatasetConfig, class_labels: list[str], image_size: int, batch_size: int
) -> tuple[tf.data.Dataset, list[ImageRecord]]:
    """Create an ordered dataset from only the held-out test split."""
    records, report = validate_dataset(dataset_config)
    if report["errors"]:
        raise ValueError("Test data validation failed: " + "; ".join(report["errors"][:3]))

    index_by_name = {dataset_config.class_mapping[label]: index for index, label in enumerate(class_labels)}
    test_records = sorted(
        (record for record in records if record.split == "test"),
        key=lambda record: (index_by_name[record.class_name], record.relative_path),
    )
    if not test_records:
        raise ValueError("No readable test images were found.")

    paths = [str(dataset_config.dataset_root / record.relative_path) for record in test_records]
    labels = [index_by_name[record.class_name] for record in test_records]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load_image(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        encoded = tf.io.read_file(path)
        image = tf.io.decode_image(encoded, channels=3, expand_animations=False)
        image.set_shape((None, None, 3))
        image = tf.image.resize(image, (image_size, image_size))
        return tf.cast(image, tf.float32), label

    return dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE), test_records


def predict_test_set(
    model_path: Path, dataset_config: DatasetConfig, image_size: int, batch_size: int
) -> EvaluationResult:
    """Load a saved Keras model and return ordered predictions for the test split."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint was not found: {model_path}")
    class_labels, class_names = load_model_class_labels(model_path, dataset_config)
    dataset, records = create_test_dataset(dataset_config, class_labels, image_size, batch_size)
    model = tf.keras.models.load_model(model_path, compile=False, safe_mode=True)
    probabilities = model.predict(dataset, verbose=1)
    if probabilities.shape[1] != len(class_labels):
        raise ValueError(
            f"Model predicts {probabilities.shape[1]} classes, but the training run records "
            f"{len(class_labels)} class labels."
        )
    y_true = np.array([class_labels.index(record.source_class) for record in records], dtype=np.int32)
    # The record order is the dataset order, and class_labels defines its integer encoding.
    y_pred = probabilities.argmax(axis=1)
    return EvaluationResult(y_true, y_pred, probabilities, records, class_labels, class_names, dataset_config.dataset_root)


def save_evaluation_artifacts(result: EvaluationResult, output_directory: Path, max_misclassified: int) -> dict[str, object]:
    """Write metric files, figures, and error-analysis samples to one directory."""
    output_directory.mkdir(parents=True, exist_ok=False)
    labels = list(range(len(result.class_names)))
    report_dict = classification_report(
        result.y_true,
        result.y_pred,
        labels=labels,
        target_names=result.class_names,
        output_dict=True,
        zero_division=0,
    )
    precision, recall, f1_score, _ = precision_recall_fscore_support(
        result.y_true, result.y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        result.y_true, result.y_pred, labels=labels, average="weighted", zero_division=0
    )
    summary: dict[str, object] = {
        "test_image_count": int(len(result.y_true)),
        "accuracy": float(accuracy_score(result.y_true, result.y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1_score": float(f1_score),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1_score": float(weighted_f1),
    }
    _write_json(summary, output_directory / "evaluation_summary.json")
    _write_classification_report(report_dict, output_directory)
    _save_confusion_matrix(result, output_directory / "confusion_matrix.png")
    roc_auc = _save_roc_curve(result, output_directory / "roc_curve.png")
    summary["one_vs_rest_roc_auc"] = roc_auc
    _write_json(summary, output_directory / "evaluation_summary.json")
    _save_misclassified_images(result, output_directory / "misclassified_images.png", max_misclassified)
    return summary


def _write_classification_report(report: dict[str, object], output_directory: Path) -> None:
    """Persist both a readable text report and a CSV report for tables."""
    with (output_directory / "classification_report.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    with (output_directory / "classification_report.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["label", "precision", "recall", "f1-score", "support"])
        for label, values in report.items():
            if isinstance(values, dict):
                writer.writerow([label, values.get("precision"), values.get("recall"), values.get("f1-score"), values.get("support")])
            else:
                writer.writerow([label, None, None, values, None])


def _save_confusion_matrix(result: EvaluationResult, output_path: Path) -> None:
    """Save count and row-normalized confusion matrices for class-level errors."""
    labels = list(range(len(result.class_names)))
    matrices = (
        (confusion_matrix(result.y_true, result.y_pred, labels=labels), "Count"),
        (confusion_matrix(result.y_true, result.y_pred, labels=labels, normalize="true"), "Recall-normalized"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(18, 7), constrained_layout=True)
    for axis, (matrix, title) in zip(axes, matrices, strict=True):
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_xticks(labels, result.class_names, rotation=35, ha="right")
        axis.set_yticks(labels, result.class_names)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_title(f"Confusion Matrix ({title})")
        figure.colorbar(image, ax=axis, fraction=0.046)
        for row, column in np.ndindex(matrix.shape):
            value = f"{matrix[row, column]:.2f}" if title != "Count" else str(int(matrix[row, column]))
            axis.text(column, row, value, ha="center", va="center", fontsize=8)
    _save_figure(figure, output_path)


def _save_roc_curve(result: EvaluationResult, output_path: Path) -> dict[str, float | None]:
    """Save one-vs-rest ROC curves using class probabilities from the model."""
    labels = list(range(len(result.class_names)))
    binarized = label_binarize(result.y_true, classes=labels)
    figure, axis = plt.subplots(figsize=(9, 8), constrained_layout=True)
    auc_values: dict[str, float | None] = {}
    for index, class_name in enumerate(result.class_names):
        positives = binarized[:, index]
        if positives.min() == positives.max():
            auc_values[class_name] = None
            continue
        false_positive_rate, true_positive_rate, _ = roc_curve(positives, result.probabilities[:, index])
        class_auc = float(auc(false_positive_rate, true_positive_rate))
        auc_values[class_name] = class_auc
        axis.plot(false_positive_rate, true_positive_rate, label=f"{class_name} (AUC={class_auc:.3f})")
    axis.plot([0, 1], [0, 1], "k--", label="No-discrimination baseline")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("One-vs-Rest ROC Curves")
    axis.legend(loc="lower right", fontsize=8)
    axis.grid(alpha=0.25)
    _save_figure(figure, output_path)
    return auc_values


def _save_misclassified_images(result: EvaluationResult, output_path: Path, max_images: int) -> None:
    """Save the most confident incorrect predictions for focused error analysis."""
    incorrect_indices = np.flatnonzero(result.y_true != result.y_pred)
    ranked_indices = sorted(
        incorrect_indices,
        key=lambda index: result.probabilities[index, result.y_pred[index]],
        reverse=True,
    )[:max_images]
    if not ranked_indices:
        figure, axis = plt.subplots(figsize=(8, 3))
        axis.text(0.5, 0.5, "No misclassified test images.", ha="center", va="center")
        axis.axis("off")
        _save_figure(figure, output_path)
        return

    columns = min(4, len(ranked_indices))
    rows = int(np.ceil(len(ranked_indices) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3.7 * rows), squeeze=False, constrained_layout=True)
    for axis in axes.flat:
        axis.axis("off")
    for axis, index in zip(axes.flat, ranked_indices, strict=True):
        record = result.records[index]
        with Image.open(result.dataset_root / record.relative_path) as image:
            axis.imshow(image.convert("RGB"))
        confidence = result.probabilities[index, result.y_pred[index]]
        axis.set_title(
            f"True: {result.class_names[result.y_true[index]]}\n"
            f"Predicted: {result.class_names[result.y_pred[index]]} ({confidence:.1%})",
            fontsize=9,
        )
        axis.axis("off")
    figure.suptitle("Most Confident Misclassified Test Images", fontsize=15)
    _save_figure(figure, output_path)


def _write_json(payload: dict[str, object], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)


def _save_figure(figure: plt.Figure, output_path: Path) -> None:
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
