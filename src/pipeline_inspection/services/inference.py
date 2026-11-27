"""Inference and local prediction-history services for the Streamlit application."""

from __future__ import annotations

import csv
import hashlib
import io
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from pipeline_inspection.data.dataset_preparation import DatasetConfig
from pipeline_inspection.explainability.gradcam import GradCamConfig, colorize_heatmap, create_heatmap
from pipeline_inspection.utils.model_metadata import load_model_class_labels


HISTORY_FIELDS = ("timestamp_utc", "filename", "image_sha256", "predicted_class", "confidence")


@dataclass(frozen=True)
class PredictionResult:
    """Model output and explainability images for one uploaded inspection image."""

    predicted_class: str
    confidence: float
    class_probabilities: dict[str, float]
    heatmap: Image.Image
    overlay: Image.Image


def load_classifier(model_path: Path) -> tf.keras.Model:
    """Load a completed Keras checkpoint for inference without its training state."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint was not found: {model_path}")
    return tf.keras.models.load_model(model_path, compile=False, safe_mode=True)


def predict_uploaded_image(
    model: tf.keras.Model,
    model_path: Path,
    image_bytes: bytes,
    dataset_config: DatasetConfig,
    image_size: int,
    gradcam_config: GradCamConfig,
) -> PredictionResult:
    """Classify an uploaded image and return a Grad-CAM overlay at original resolution."""
    _, class_names = load_model_class_labels(model_path, dataset_config)
    with Image.open(io.BytesIO(image_bytes)) as image:
        original = image.convert("RGB").copy()
    resized = tf.image.resize(tf.cast(np.asarray(original), tf.float32), (image_size, image_size))
    image_batch = tf.expand_dims(resized, axis=0)
    probabilities = model.predict(image_batch, verbose=0)[0]
    if len(probabilities) != len(class_names):
        raise ValueError("Model output count does not match the recorded class labels.")

    predicted_index = int(probabilities.argmax())
    heatmap_values = create_heatmap(model, image_batch, predicted_index, gradcam_config.target_layer)
    heatmap = colorize_heatmap(heatmap_values, original.size, gradcam_config.colormap)
    overlay = Image.blend(original, heatmap, gradcam_config.overlay_alpha)
    return PredictionResult(
        predicted_class=class_names[predicted_index],
        confidence=float(probabilities[predicted_index]),
        class_probabilities={name: float(score) for name, score in zip(class_names, probabilities, strict=True)},
        heatmap=heatmap,
        overlay=overlay,
    )


def append_prediction_history(history_path: Path, filename: str, image_bytes: bytes, result: PredictionResult) -> None:
    """Append minimal, non-image prediction metadata for local inspection history."""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    should_write_header = not history_path.exists()
    with history_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=HISTORY_FIELDS)
        if should_write_header:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "filename": filename,
                "image_sha256": hashlib.sha256(image_bytes).hexdigest(),
                "predicted_class": result.predicted_class,
                "confidence": f"{result.confidence:.6f}",
            }
        )


def read_prediction_history(history_path: Path, limit: int = 100) -> list[dict[str, str]]:
    """Read newest first from the compact local prediction-history CSV."""
    if not history_path.is_file():
        return []
    with history_path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return list(reversed(rows[-limit:]))
