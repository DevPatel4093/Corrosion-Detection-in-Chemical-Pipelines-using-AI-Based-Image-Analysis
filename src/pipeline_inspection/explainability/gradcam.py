"""Grad-CAM generation for individual Keras image-classifier predictions."""

from __future__ import annotations

import json
from dataclasses import dataclass
import os
from pathlib import Path

# Keep Matplotlib's cache inside the project when user-profile directories are restricted.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[3] / "artifacts" / ".matplotlib"))

import matplotlib
import numpy as np
import tensorflow as tf
import yaml
from PIL import Image

from pipeline_inspection.data.dataset_preparation import DatasetConfig
from pipeline_inspection.utils.model_metadata import load_model_class_labels


@dataclass(frozen=True)
class GradCamConfig:
    """Rendering settings loaded from the explainability YAML file."""

    target_layer: str
    colormap: str
    overlay_alpha: float


def load_gradcam_config(config_path: Path) -> GradCamConfig:
    """Load Grad-CAM settings and validate the alpha blend range."""
    with config_path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    settings = raw["gradcam"]
    alpha = float(settings["overlay_alpha"])
    if not 0 <= alpha <= 1:
        raise ValueError("gradcam.overlay_alpha must be between 0 and 1.")
    return GradCamConfig(str(settings["target_layer"]), str(settings["colormap"]), alpha)


def load_image_for_model(image_path: Path, image_size: int) -> tuple[Image.Image, tf.Tensor]:
    """Return an original RGB image and a resized 0-255 model input batch."""
    with Image.open(image_path) as image:
        original = image.convert("RGB").copy()
    model_image = tf.image.resize(tf.cast(np.asarray(original), tf.float32), (image_size, image_size))
    return original, tf.expand_dims(model_image, axis=0)


def resolve_target_layer(
    model: tf.keras.Model, target_layer_name: str
) -> tuple[tf.keras.layers.Layer, tf.keras.Model | None]:
    """Find the named convolutional layer and its optional nested backbone."""
    for layer in reversed(model.layers):
        if layer.name == target_layer_name:
            return layer, None
        if isinstance(layer, tf.keras.Model):
            try:
                return layer.get_layer(target_layer_name), layer
            except ValueError:
                continue
    raise ValueError(f"Grad-CAM target layer '{target_layer_name}' was not found in the model.")


def create_heatmap(
    model: tf.keras.Model, image_batch: tf.Tensor, class_index: int, target_layer_name: str
) -> np.ndarray:
    """Calculate a normalized Grad-CAM heatmap for one class score."""
    target_layer, backbone = resolve_target_layer(model, target_layer_name)
    with tf.GradientTape() as tape:
        if backbone is None:
            gradient_model = tf.keras.Model(model.inputs, [target_layer.output, model.output])
            convolution_outputs, predictions = gradient_model(image_batch, training=False)
        else:
            # Rebuild the classifier head from the nested backbone output so the
            # class score and target activation belong to one gradient graph.
            backbone_gradient_model = tf.keras.Model(
                backbone.inputs, [target_layer.output, backbone.output]
            )
            convolution_outputs, features = backbone_gradient_model(image_batch, training=False)
            predictions = features
            backbone_index = model.layers.index(backbone)
            for layer in model.layers[backbone_index + 1 :]:
                predictions = layer(predictions, training=False)
        class_score = predictions[:, class_index]
    gradients = tape.gradient(class_score, convolution_outputs)
    pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
    weighted_feature_maps = convolution_outputs[0] * pooled_gradients
    heatmap = tf.reduce_sum(weighted_feature_maps, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    maximum = tf.reduce_max(heatmap)
    normalized = tf.where(maximum > 0, heatmap / maximum, tf.zeros_like(heatmap))
    return normalized.numpy()


def save_gradcam_artifacts(
    model_path: Path,
    image_path: Path,
    dataset_config: DatasetConfig,
    image_size: int,
    gradcam_config: GradCamConfig,
    output_directory: Path,
    class_index: int | None = None,
) -> dict[str, object]:
    """Predict one image and save raw heatmap, overlay, and explanation metadata."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint was not found: {model_path}")
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image was not found: {image_path}")
    output_directory.mkdir(parents=True, exist_ok=False)

    _, class_names = load_model_class_labels(model_path, dataset_config)
    model = tf.keras.models.load_model(model_path, compile=False, safe_mode=True)
    original, image_batch = load_image_for_model(image_path, image_size)
    probabilities = model.predict(image_batch, verbose=0)[0]
    if len(probabilities) != len(class_names):
        raise ValueError("Model output count does not match the recorded class label count.")
    selected_index = int(probabilities.argmax()) if class_index is None else class_index
    if not 0 <= selected_index < len(class_names):
        raise ValueError(f"class_index must be between 0 and {len(class_names) - 1}.")

    heatmap = create_heatmap(model, image_batch, selected_index, gradcam_config.target_layer)
    color_heatmap = colorize_heatmap(heatmap, original.size, gradcam_config.colormap)
    color_heatmap.save(output_directory / "heatmap.png")
    Image.blend(original, color_heatmap, gradcam_config.overlay_alpha).save(output_directory / "heatmap_overlay.png")

    predicted_index = int(probabilities.argmax())
    prediction = {
        "input_image": str(image_path.resolve()),
        "predicted_class": class_names[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "explained_class": class_names[selected_index],
        "explained_class_confidence": float(probabilities[selected_index]),
        "class_probabilities": {class_name: float(score) for class_name, score in zip(class_names, probabilities, strict=True)},
        "gradcam_target_layer": gradcam_config.target_layer,
        "explanation": (
            f"The model predicts {class_names[predicted_index]} with {probabilities[predicted_index]:.1%} confidence. "
            f"The overlay highlights regions that contributed positively to the {class_names[selected_index]} score. "
            "It is a model-attention aid, not a pixel-accurate defect boundary or proof of causation."
        ),
    }
    with (output_directory / "prediction_explanation.json").open("w", encoding="utf-8") as file:
        json.dump(prediction, file, indent=2)
    return prediction


def colorize_heatmap(
    heatmap: np.ndarray,
    original_size: tuple[int, int],
    colormap_name: str,
) -> Image.Image:
    """Resize a normalized heatmap and color it for transparent visual overlay."""
    resized = Image.fromarray(
        np.uint8(np.clip(heatmap, 0, 1) * 255),
        mode="L",
    ).resize(original_size, Image.Resampling.BILINEAR)

    colormap = matplotlib.colormaps.get_cmap(colormap_name)
    colored = colormap(np.asarray(resized) / 255.0)[..., :3]

    return Image.fromarray(np.uint8(colored * 255), mode="RGB")
