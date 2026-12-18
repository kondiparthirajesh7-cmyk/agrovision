"""Confidence calibration (Temperature Scaling) and Expected Calibration Error (ECE)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def apply_temperature_scaling(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply post-hoc temperature scaling to softmax probabilities.

    Uses the identity `softmax(log(p) / T)` which is invariant to the additive
    log-partition constant lost during softmax normalization.

    Args:
        probs: 2D array `(N, C)` or 1D array `(C,)` of predicted probabilities.
        temperature: Positive scalar temperature `T` (`T > 1` softens overconfidence).

    Returns:
        Calibrated probability array of the same shape as `probs`.
    """
    if temperature <= 0:
        raise ValueError(f"Temperature must be positive, got {temperature}.")

    arr = np.asarray(probs, dtype=np.float64)
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[np.newaxis, :]

    clipped = np.clip(arr, 1e-7, 1.0)
    scaled_logits = np.log(clipped) / float(temperature)
    scaled_logits -= np.max(scaled_logits, axis=1, keepdims=True)
    exp_logits = np.exp(scaled_logits)
    calibrated = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    return calibrated[0] if was_1d else calibrated


def _negative_log_likelihood(probs: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    """Compute mean cross-entropy loss for a candidate temperature."""
    cal_probs = apply_temperature_scaling(probs, temperature)
    idx = np.arange(len(labels))
    true_probs = np.clip(cal_probs[idx, labels], 1e-12, 1.0)
    return float(-np.mean(np.log(true_probs)))


def fit_temperature(
    val_probs: np.ndarray,
    val_labels: np.ndarray,
    t_min: float = 0.2,
    t_max: float = 5.0,
    n_iter: int = 50,
) -> float:
    """Fit optimal scalar temperature on validation predictions via golden-section search.

    Must be fit strictly on the validation split (never on the test split).

    Args:
        val_probs: Validation probability matrix `(N, C)`.
        val_labels: Validation ground-truth integer labels `(N,)`.
        t_min: Lower temperature bound.
        t_max: Upper temperature bound.
        n_iter: Number of golden-section search iterations.

    Returns:
        Optimal scalar temperature rounded to 4 decimal places.
    """
    probs = np.asarray(val_probs, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.int32)
    if probs.ndim != 2 or len(probs) != len(labels) or len(labels) == 0:
        raise ValueError("Invalid validation probabilities or labels for temperature fitting.")

    phi = (1.0 + np.sqrt(5.0)) / 2.0
    inv_phi = 1.0 / phi

    a, b = float(t_min), float(t_max)
    c = b - (b - a) * inv_phi
    d = a + (b - a) * inv_phi
    fc = _negative_log_likelihood(probs, labels, c)
    fd = _negative_log_likelihood(probs, labels, d)

    for _ in range(n_iter):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - (b - a) * inv_phi
            fc = _negative_log_likelihood(probs, labels, c)
        else:
            a, c, fc = c, d, fd
            d = a + (b - a) * inv_phi
            fd = _negative_log_likelihood(probs, labels, d)

    best_t = (a + b) / 2.0
    return round(float(best_t), 4)


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, pd.DataFrame]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability stats."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int32)

    confidences = np.max(probs_arr, axis=1)
    predictions = np.argmax(probs_arr, axis=1)
    accuracies = (predictions == labels_arr).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    rows: list[dict[str, float | int]] = []
    ece = 0.0
    total = max(1, len(labels_arr))

    for i in range(int(n_bins)):
        low, high = float(bin_edges[i]), float(bin_edges[i + 1])
        if i == int(n_bins) - 1:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences >= low) & (confidences < high)

        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / total) * abs(avg_acc - avg_conf)
        else:
            avg_conf = (low + high) / 2.0
            avg_acc = 0.0

        rows.append(
            {
                "bin_low": round(low, 2),
                "bin_high": round(high, 2),
                "bin_mid": round((low + high) / 2.0, 3),
                "count": count,
                "avg_confidence": round(avg_conf, 4),
                "avg_accuracy": round(avg_acc, 4),
            }
        )

    return round(float(ece), 5), pd.DataFrame(rows)


def plot_reliability_diagram(
    bin_df_before: pd.DataFrame,
    bin_df_after: pd.DataFrame,
    ece_before: float,
    ece_after: float,
    temperature: float,
    output_path: str | Path,
    dpi: int = 150,
) -> Path:
    """Save side-by-side Reliability Diagrams before and after temperature scaling."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    panels = [
        (axes[0], bin_df_before, f"Uncalibrated (ECE = {ece_before:.4f})", "#d32f2f"),
        (
            axes[1],
            bin_df_after,
            f"Temperature Scaled T={temperature:.3f} (ECE = {ece_after:.4f})",
            "#2e7d32",
        ),
    ]

    for ax, df, title, color in panels:
        non_empty = df[df["count"] > 0]
        width = 0.8 / max(1, len(df))
        ax.bar(
            non_empty["bin_mid"],
            non_empty["avg_accuracy"],
            width=width,
            color=color,
            alpha=0.75,
            edgecolor="black",
            label="Empirical Accuracy",
        )
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
        ax.set_title(title)
        ax.set_xlabel("Predicted Confidence")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(loc="upper left")

    axes[0].set_ylabel("Accuracy")
    fig.suptitle("AgroVision - Confidence Calibration Reliability Diagram", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def save_calibration_params(
    payload: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Persist fitted temperature scaling parameters to JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
