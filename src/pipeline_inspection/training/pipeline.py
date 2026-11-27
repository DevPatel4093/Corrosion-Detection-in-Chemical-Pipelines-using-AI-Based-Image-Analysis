"""Reproducible TensorFlow/Keras training pipeline for EfficientNetB0."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
import yaml

from pipeline_inspection.data.dataset_preparation import DatasetConfig
from pipeline_inspection.models.transfer_learning import build_efficientnetb0_classifier


@dataclass(frozen=True)
class TrainingConfig:
    """Runtime settings loaded from the training YAML file."""

    image_size: int
    batch_size: int
    validation_split: float
    split_seed: int
    cache_in_memory: bool
    weights: str | None
    dropout_rate: float
    dense_units: int
    backbone_trainable: bool
    epochs: int
    learning_rate: float
    early_stopping: dict[str, Any]
    reduce_lr_on_plateau: dict[str, Any]
    model_checkpoint: dict[str, Any]


def load_training_config(config_path: Path) -> TrainingConfig:
    """Load and validate training settings from YAML."""
    with config_path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    if not isinstance(raw, dict):
        raise ValueError("Training configuration must contain a YAML mapping.")

    data = raw["data"]
    model = raw["model"]
    optimization = raw["optimization"]
    callbacks = raw["callbacks"]
    validation_split = float(data["validation_split"])
    if not 0 < validation_split < 1:
        raise ValueError("data.validation_split must be between 0 and 1.")

    return TrainingConfig(
        image_size=int(data["image_size"]),
        batch_size=int(data["batch_size"]),
        validation_split=validation_split,
        split_seed=int(data["split_seed"]),
        cache_in_memory=bool(data["cache_in_memory"]),
        weights=model["weights"],
        dropout_rate=float(model["dropout_rate"]),
        dense_units=int(model["dense_units"]),
        backbone_trainable=bool(model["backbone_trainable"]),
        epochs=int(optimization["epochs"]),
        learning_rate=float(optimization["learning_rate"]),
        early_stopping=dict(callbacks["early_stopping"]),
        reduce_lr_on_plateau=dict(callbacks["reduce_lr_on_plateau"]),
        model_checkpoint=dict(callbacks["model_checkpoint"]),
    )


def set_global_seed(seed: int) -> None:
    """Set Python, NumPy, and TensorFlow seeds for repeatable split behavior."""
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def class_directory_names(dataset_config: DatasetConfig) -> list[str]:
    """Return the configured source directory order as stable integer labels."""
    return list(dataset_config.class_mapping.keys())


def create_datasets(
    dataset_config: DatasetConfig, training_config: TrainingConfig
) -> tuple[tf.data.Dataset, tf.data.Dataset, list[str]]:
    """Build deterministic train/validation datasets from the source train split.

    The separate test split is intentionally excluded from this function and is
    reserved for Phase 7 evaluation.
    """
    train_directory = dataset_config.dataset_root / "train"
    class_names = class_directory_names(dataset_config)
    common_arguments = {
        "labels": "inferred",
        "label_mode": "int",
        "class_names": class_names,
        "color_mode": "rgb",
        "batch_size": training_config.batch_size,
        "image_size": (training_config.image_size, training_config.image_size),
        "shuffle": True,
        "seed": training_config.split_seed,
        "validation_split": training_config.validation_split,
    }
    train_dataset = tf.keras.utils.image_dataset_from_directory(
        train_directory, subset="training", **common_arguments
    )
    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        train_directory, subset="validation", **common_arguments
    )

    autotune = tf.data.AUTOTUNE
    if training_config.cache_in_memory:
        train_dataset = train_dataset.cache()
        validation_dataset = validation_dataset.cache()
    return train_dataset.prefetch(autotune), validation_dataset.prefetch(autotune), class_names


def create_callbacks(training_config: TrainingConfig, run_directory: Path) -> list[tf.keras.callbacks.Callback]:
    """Create early stopping, best-model checkpointing, LR scheduling, and TensorBoard logs."""
    checkpoint_path = run_directory / "best_model.keras"
    tensorboard_directory = run_directory / "tensorboard"
    return [
        tf.keras.callbacks.EarlyStopping(
            **training_config.early_stopping,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            **training_config.model_checkpoint,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            **training_config.reduce_lr_on_plateau,
            verbose=1,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=tensorboard_directory,
            histogram_freq=1,
            update_freq="epoch",
        ),
        tf.keras.callbacks.CSVLogger(run_directory / "training_history.csv"),
    ]


def train(
    dataset_config: DatasetConfig,
    training_config: TrainingConfig,
    artifacts_root: Path,
    run_name: str | None = None,
) -> Path:
    """Train the selected model and save the best checkpoint automatically."""
    set_global_seed(training_config.split_seed)
    train_dataset, validation_dataset, class_names = create_datasets(dataset_config, training_config)
    model = build_efficientnetb0_classifier(
        image_size=training_config.image_size,
        class_count=len(class_names),
        dropout_rate=training_config.dropout_rate,
        dense_units=training_config.dense_units,
        weights=training_config.weights,
        backbone_trainable=training_config.backbone_trainable,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=training_config.learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

    resolved_run_name = run_name or datetime.now(UTC).strftime("efficientnetb0_%Y%m%dT%H%M%SZ")
    run_directory = artifacts_root / resolved_run_name
    run_directory.mkdir(parents=True, exist_ok=False)
    (run_directory / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    model.summary(print_fn=lambda line: _append_line(run_directory / "model_summary.txt", line))

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=training_config.epochs,
        callbacks=create_callbacks(training_config, run_directory),
    )
    (run_directory / "history.json").write_text(json.dumps(history.history, indent=2), encoding="utf-8")
    return run_directory


def _append_line(output_path: Path, line: str) -> None:
    """Write the Keras summary one line at a time without retaining it in memory."""
    with output_path.open("a", encoding="utf-8") as file:
        file.write(f"{line}\n")
