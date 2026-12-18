"""Baseline 3-block CNN architecture for tomato leaf disease classification."""

from __future__ import annotations

from typing import Sequence

import tensorflow as tf


def build_baseline_cnn(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 10,
    conv_filters: Sequence[int] = (32, 64, 128),
    kernel_size: int = 3,
    dense_units: int = 128,
    dropout_rate: float = 0.30,
) -> tf.keras.Model:
    """Build a lightweight 3-block CNN using the Keras Functional API.

    Uses `BatchNormalization` + `GlobalAveragePooling2D` to keep parameter count
    low for laptop CPU training and expose named convolutional feature maps for
    Grad-CAM in later evaluation phases.

    Args:
        input_shape: Input tensor shape `(height, width, channels)` in `[0, 1]`.
        num_classes: Number of target disease classes.
        conv_filters: Filter counts for the 3 convolutional blocks.
        kernel_size: Spatial convolution kernel size.
        dense_units: Hidden units in the classification dense layer.
        dropout_rate: Dropout probability before the dense layer.

    Returns:
        Uncompiled `tf.keras.Model` instance.
    """
    if len(conv_filters) != 3:
        raise ValueError(f"Baseline CNN expects exactly 3 conv blocks, got {conv_filters}.")
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

    inputs = tf.keras.Input(shape=input_shape, name="input_image")
    x = inputs

    for idx, filters in enumerate(conv_filters, start=1):
        conv_name = "last_conv" if idx == len(conv_filters) else f"conv_block_{idx}"
        relu_name = "last_conv_relu" if idx == len(conv_filters) else f"relu_block_{idx}"
        x = tf.keras.layers.Conv2D(
            filters=int(filters),
            kernel_size=kernel_size,
            padding="same",
            use_bias=False,
            name=conv_name,
        )(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn_block_{idx}")(x)
        x = tf.keras.layers.ReLU(name=relu_name)(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2), name=f"pool_block_{idx}")(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dropout(rate=float(dropout_rate), name="dropout_1")(x)
    x = tf.keras.layers.Dense(units=int(dense_units), activation="relu", name="fc_1")(x)
    x = tf.keras.layers.Dropout(rate=float(dropout_rate) * 0.5, name="dropout_2")(x)
    outputs = tf.keras.layers.Dense(
        units=int(num_classes),
        activation="softmax",
        name="predictions",
    )(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="agrovision_baseline_cnn")


def compile_classifier(
    model: tf.keras.Model,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Compile a multi-class classifier with Adam and sparse categorical cross-entropy."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(learning_rate)),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model
