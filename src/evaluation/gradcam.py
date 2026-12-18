"""Grad-CAM explainability supporting both flat CNNs and nested MobileNetV2 backbones."""

from __future__ import annotations

import cv2
import numpy as np
import tensorflow as tf


def _find_nested_backbone_index(model: tf.keras.Model) -> int | None:
    """Return index of the nested backbone submodel if present, else None."""
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model):
            return idx
    return None


def _find_last_conv_layer_name(model: tf.keras.Model) -> str:
    """Locate the final convolutional/activation feature map layer in a flat model."""
    for preferred in ("last_conv_relu", "last_conv"):
        if any(layer.name == preferred for layer in model.layers):
            return preferred

    for layer in reversed(model.layers):
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
            return layer.name
    raise ValueError(f"Could not find a convolutional layer in model '{model.name}'.")


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    rgb_float_image: np.ndarray,
    class_idx: int | None = None,
) -> np.ndarray:
    """Compute a normalized `[0.0, 1.0]` Grad-CAM heatmap for a single preprocessed image.

    Handles both nested transfer-learning backbones (e.g., MobileNetV2 wrapped
    inside a classifier) and flat CNN architectures cleanly across Keras 2 and 3.

    Args:
        model: Loaded `tf.keras.Model` classifier.
        rgb_float_image: Preprocessed `(H, W, 3)` RGB `float32` array in `[0.0, 1.0]`.
        class_idx: Target class index to explain. Defaults to top predicted class.

    Returns:
        2D `float32` heatmap resized to `(H, W)` with values in `[0.0, 1.0]`.
    """
    if rgb_float_image.ndim != 3:
        raise ValueError(f"Expected 3D image (H, W, C), got shape {rgb_float_image.shape}.")

    target_h, target_w = rgb_float_image.shape[:2]
    img_batch = tf.convert_to_tensor(rgb_float_image[np.newaxis, ...], dtype=tf.float32)

    backbone_idx = _find_nested_backbone_index(model)

    if backbone_idx is not None:
        # Step through pre-backbone -> backbone (watched) -> head layers so gradients
        # flow cleanly across nested Model boundaries in any Keras version.
        with tf.GradientTape() as tape:
            x = img_batch
            for layer in model.layers[:backbone_idx]:
                if isinstance(layer, tf.keras.layers.InputLayer):
                    continue
                x = layer(x, training=False)

            conv_outputs = model.layers[backbone_idx](x, training=False)
            tape.watch(conv_outputs)

            head_x = conv_outputs
            for layer in model.layers[backbone_idx + 1 :]:
                head_x = layer(head_x, training=False)
            preds = head_x

            target = int(tf.argmax(preds[0])) if class_idx is None else int(class_idx)
            class_channel = preds[:, target]

        grads = tape.gradient(class_channel, conv_outputs)
    else:
        conv_name = _find_last_conv_layer_name(model)
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(conv_name).output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(img_batch, training=False)
            target = int(tf.argmax(preds[0])) if class_idx is None else int(class_idx)
            class_channel = preds[:, target]

        grads = tape.gradient(class_channel, conv_outputs)

    if grads is None:
        return np.zeros((target_h, target_w), dtype=np.float32)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = tf.reduce_max(heatmap)
    if float(max_val) > 1e-8:
        heatmap = heatmap / max_val

    heatmap_np = heatmap.numpy().astype(np.float32)
    resized = cv2.resize(heatmap_np, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return np.clip(resized, 0.0, 1.0).astype(np.float32)


def overlay_gradcam(
    rgb_float_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.40,
) -> np.ndarray:
    """Blend a `[0, 1]` Grad-CAM heatmap onto an RGB `[0, 1]` image as `uint8` RGB."""
    base_uint8 = np.clip(rgb_float_image * 255.0, 0, 255).astype(np.uint8)
    heat_uint8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)

    colored_bgr = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    blended = cv2.addWeighted(base_uint8, 1.0 - float(alpha), colored_rgb, float(alpha), 0.0)
    return blended.astype(np.uint8)
