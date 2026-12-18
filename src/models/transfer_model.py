"""Transfer learning model builder (MobileNetV2) and class-weight helpers."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

from src.utils.logger import setup_logger

logger = setup_logger("agrovision.models.transfer_model")

BACKBONE_LAYER_NAME = "mobilenetv2_backbone"


def compute_balanced_class_weights(labels: Sequence[int] | np.ndarray) -> dict[int, float]:
    """Compute balanced class weights from training labels only.

    Args:
        labels: 1D sequence of integer class indices from the training split.

    Returns:
        Mapping `{class_idx: weight}` suitable for `model.fit(class_weight=...)`.

    Raises:
        ValueError: If `labels` is empty.
    """
    arr = np.asarray(labels, dtype=np.int32)
    if arr.size == 0:
        raise ValueError("Cannot compute class weights from empty training labels.")

    unique_classes = np.unique(arr)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=arr,
    )
    weight_dict = {int(cls): round(float(w), 6) for cls, w in zip(unique_classes, weights)}
    logger.info("Computed balanced class weights for %d classes: %s", len(weight_dict), weight_dict)
    return weight_dict


def build_mobilenetv2_classifier(
    input_shape: tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 10,
    weights: str | None = "imagenet",
    dense_units: int = 128,
    dropout_rate: float = 0.30,
) -> tf.keras.Model:
    """Build a MobileNetV2 transfer learning classifier with frozen backbone.

    Inputs are expected in `[0.0, 1.0]` RGB (matching `preprocess.py`); a
    serializable `Rescaling(2.0, offset=-1.0)` layer inside the graph maps them
    to MobileNetV2's required `[-1.0, 1.0]` range to preserve train/serve parity.

    Args:
        input_shape: Input tensor shape `(height, width, channels)`.
        num_classes: Number of target disease classes.
        weights: Pretrained weights identifier (`'imagenet'` or `None` for tests).
        dense_units: Hidden dense layer width in the classification head.
        dropout_rate: Dropout probability before the dense head.

    Returns:
        Uncompiled `tf.keras.Model` with `mobilenetv2_backbone` frozen.
    """
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape, name="input_image")
    x = tf.keras.layers.Rescaling(scale=2.0, offset=-1.0, name="mobilenet_rescale")(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dropout(rate=float(dropout_rate), name="dropout_1")(x)
    x = tf.keras.layers.Dense(units=int(dense_units), activation="relu", name="fc_1")(x)
    x = tf.keras.layers.Dropout(rate=float(dropout_rate) * 0.5, name="dropout_2")(x)
    outputs = tf.keras.layers.Dense(
        units=int(num_classes),
        activation="softmax",
        name="predictions",
    )(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="agrovision_mobilenetv2")


def get_backbone_layer(
    model: tf.keras.Model,
    backbone_name: str = BACKBONE_LAYER_NAME,
) -> tf.keras.Model:
    """Locate the nested pretrained backbone submodel inside `model`."""
    try:
        layer = model.get_layer(backbone_name)
        if isinstance(layer, tf.keras.Model):
            return layer
    except ValueError:
        pass

    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            return layer
    raise ValueError(f"No nested backbone submodel found in '{model.name}'.")


def unfreeze_backbone_for_finetuning(
    model: tf.keras.Model,
    unfreeze_last_n_layers: int = 30,
    backbone_name: str = BACKBONE_LAYER_NAME,
) -> int:
    """Unfreeze the top `unfreeze_last_n_layers` of the backbone, keeping BatchNorm frozen.

    Keeping `BatchNormalization` layers frozen during fine-tuning prevents small
    fine-tuning batches from corrupting ImageNet running mean/variance stats.

    Args:
        model: Model created by `build_mobilenetv2_classifier`.
        unfreeze_last_n_layers: Number of trailing backbone layers to unfreeze.
        backbone_name: Name of the nested backbone submodel.

    Returns:
        Count of trainable backbone layers after unfreezing.
    """
    if unfreeze_last_n_layers <= 0:
        raise ValueError(f"unfreeze_last_n_layers must be positive, got {unfreeze_last_n_layers}.")

    backbone = get_backbone_layer(model, backbone_name=backbone_name)
    backbone.trainable = True

    total_layers = len(backbone.layers)
    freeze_until = max(0, total_layers - int(unfreeze_last_n_layers))

    trainable_count = 0
    for idx, layer in enumerate(backbone.layers):
        if idx < freeze_until or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True
            trainable_count += 1

    logger.info(
        "Unfroze %d non-BN layers in '%s' (frozen first %d/%d layers + all BatchNorm).",
        trainable_count,
        backbone_name,
        freeze_until,
        total_layers,
    )
    return trainable_count
