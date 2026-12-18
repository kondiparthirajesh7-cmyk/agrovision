"""OpenCV color-segmentation estimate of affected tomato leaf area and severity."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def estimate_leaf_severity(rgb_float_image: np.ndarray) -> dict[str, Any]:
    """Estimate visible leaf symptom severity via HSV color segmentation.

    Clearly labeled as a visual heuristic estimate (not a clinical or lab measurement).

    Args:
        rgb_float_image: Preprocessed `(H, W, 3)` RGB array with values in `[0.0, 1.0]`.

    Returns:
        Dictionary with `affected_pct` (0-100), `level` (`Mild` | `Moderate` | `Severe`),
        `badge_color`, and `note`.
    """
    if rgb_float_image is None or rgb_float_image.ndim != 3 or rgb_float_image.shape[2] != 3:
        raise ValueError("Expected a 3-channel RGB image array for severity estimation.")

    rgb_uint8 = np.clip(rgb_float_image * 255.0, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Segment botanical leaf foreground away from neutral gray/white lab backgrounds.
    leaf_mask = (sat >= 25) & (val >= 25) & (hue <= 98)
    leaf_pixels = int(np.sum(leaf_mask))
    if leaf_pixels < 0.05 * rgb_uint8.shape[0] * rgb_uint8.shape[1]:
        leaf_mask = np.ones((rgb_uint8.shape[0], rgb_uint8.shape[1]), dtype=bool)
        leaf_pixels = int(leaf_mask.size)

    # Healthy chlorophyll tissue generally sits around OpenCV hue 35..85 with moderate brightness.
    healthy_green = leaf_mask & (hue >= 34) & (hue <= 88) & (val >= 60)
    # Chlorotic (yellowing) or necrotic/brown lesions inside the leaf silhouette.
    affected_mask = leaf_mask & (~healthy_green)

    affected_pct = round(min(100.0, max(0.0, float(np.sum(affected_mask)) / leaf_pixels * 100.0)), 1)

    if affected_pct < 15.0:
        level = "Mild"
        badge_color = "green"
    elif affected_pct < 40.0:
        level = "Moderate"
        badge_color = "orange"
    else:
        level = "Severe"
        badge_color = "red"

    return {
        "affected_pct": affected_pct,
        "level": level,
        "badge_color": badge_color,
        "is_estimate": True,
        "note": "Visual color-segmentation estimate only; confirm severity by scouting the full plant.",
    }
