"""TensorFlow/Keras factory for the selected transfer-learning architecture."""

from __future__ import annotations

import tensorflow as tf


def build_efficientnetb0_classifier(
    image_size: int,
    class_count: int,
    dropout_rate: float,
    dense_units: int,
    weights: str | None = "imagenet",
    backbone_trainable: bool = False,
) -> tf.keras.Model:
    """Build EfficientNetB0 with a small classification head for pipeline defects.

    EfficientNetB0 includes its own input rescaling layer and expects RGB pixels
    in the 0-255 range. The initial frozen backbone stage is intentional for
    stable transfer learning on this domain-specific dataset.
    """
    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="image")
    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights=weights,
        input_tensor=inputs,
    )
    backbone.trainable = backbone_trainable
    features = backbone(inputs, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(features)
    features = tf.keras.layers.Dropout(dropout_rate, name="dropout")(features)
    features = tf.keras.layers.Dense(dense_units, activation="relu", name="classification_dense")(features)
    outputs = tf.keras.layers.Dense(class_count, activation="softmax", name="class_probabilities")(features)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="pipeline_efficientnetb0")
