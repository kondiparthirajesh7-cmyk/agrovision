"""Comprehensive model evaluation: confusion matrix, per-class F1, errors, calibration, Grad-CAM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.preprocess import build_tf_dataset, preprocess_image_from_path
from src.evaluation.calibration import (
    apply_temperature_scaling,
    compute_ece,
    fit_temperature,
    plot_reliability_diagram,
    save_calibration_params,
)
from src.evaluation.gradcam import compute_gradcam_heatmap, overlay_gradcam
from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_logger
from src.utils.seed import set_global_seed

logger = setup_logger("agrovision.evaluation.metrics")


def _short_label(class_name: str) -> str:
    """Strip common Tomato___ prefix for readable chart labels."""
    for prefix in ("Tomato___", "Tomato__"):
        if class_name.startswith(prefix):
            return class_name[len(prefix) :]
    return class_name


def _plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_path: Path,
    dpi: int = 150,
) -> Path:
    """Save row-normalized confusion matrix annotated with raw counts."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.where(row_sums == 0, 1, row_sums), dtype=np.float64)

    short_names = [_short_label(c) for c in class_names]
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.0f}%)"

    fig_size = max(7.0, 0.9 * len(class_names))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Greens",
        xticklabels=short_names,
        yticklabels=short_names,
        vmin=0.0,
        vmax=1.0,
        ax=ax,
    )
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title("AgroVision - Test Confusion Matrix (Count & Row %)")
    plt.xticks(rotation=35, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def _plot_error_analysis_grid(
    errors_df: pd.DataFrame,
    output_path: Path,
    image_size: tuple[int, int],
    max_items: int = 9,
    dpi: int = 150,
) -> Path:
    """Plot top highest-confidence misclassified test samples for error analysis."""
    if errors_df.empty:
        fig, ax = plt.subplots(figsize=(6, 2.5))
        ax.text(0.5, 0.5, "Zero misclassifications on test split!", ha="center", va="center")
        ax.axis("off")
        fig.savefig(output_path, dpi=dpi)
        plt.close(fig)
        return output_path

    top = errors_df.head(max_items)
    n = len(top)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.8 * rows), squeeze=False)
    for idx in range(rows * cols):
        ax = axes[idx // cols, idx % cols]
        ax.axis("off")
        if idx < n:
            row = top.iloc[idx]
            img = preprocess_image_from_path(row["filepath"], image_size=image_size)
            ax.imshow(img)
            ax.set_title(
                f"True: {_short_label(str(row['true_class']))}\n"
                f"Pred: {_short_label(str(row['pred_class']))} ({row['calibrated_confidence']:.2%})",
                fontsize=8.5,
                color="#b71c1c",
            )

    fig.suptitle("AgroVision - Highest-Confidence Misclassifications", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def _plot_gradcam_samples(
    model: tf.keras.Model,
    test_df: pd.DataFrame,
    errors_df: pd.DataFrame,
    idx_to_class: dict[str, str],
    image_size: tuple[int, int],
    alpha: float,
    n_samples: int,
    seed: int,
    output_path: Path,
    dpi: int = 150,
) -> Path:
    """Save side-by-side original and Grad-CAM overlay images for qualitative inspection."""
    selected_paths: list[dict[str, Any]] = []
    if not errors_df.empty:
        for _, row in errors_df.head(min(2, len(errors_df))).iterrows():
            selected_paths.append(
                {
                    "filepath": row["filepath"],
                    "true_class": row["true_class"],
                    "pred_class": row["pred_class"],
                    "tag": "ERROR",
                }
            )

    remaining = max(0, n_samples - len(selected_paths))
    already = {item["filepath"] for item in selected_paths}
    pool = test_df[~test_df["filepath"].isin(already)]
    if remaining > 0 and not pool.empty:
        sampled = pool.sample(n=min(remaining, len(pool)), random_state=seed)
        for _, row in sampled.iterrows():
            selected_paths.append(
                {
                    "filepath": row["filepath"],
                    "true_class": row["class_name"],
                    "pred_class": None,
                    "tag": "SAMPLE",
                }
            )

    n = len(selected_paths)
    fig, axes = plt.subplots(n, 2, figsize=(7.0, 3.0 * max(1, n)), squeeze=False)
    for row_idx, item in enumerate(selected_paths):
        rgb = preprocess_image_from_path(item["filepath"], image_size=image_size)
        probs = model.predict(rgb[np.newaxis, ...], verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        pred_name = idx_to_class[str(pred_idx)]
        heatmap = compute_gradcam_heatmap(model, rgb, class_idx=pred_idx)
        overlay = overlay_gradcam(rgb, heatmap, alpha=alpha)

        axes[row_idx, 0].imshow(rgb)
        axes[row_idx, 0].set_title(
            f"[{item['tag']}] True: {_short_label(str(item['true_class']))}",
            fontsize=9,
        )
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(overlay)
        axes[row_idx, 1].set_title(
            f"Grad-CAM Pred: {_short_label(pred_name)} ({probs[pred_idx]:.2%})",
            fontsize=9,
        )
        axes[row_idx, 1].axis("off")

    fig.suptitle("AgroVision - Grad-CAM Spatial Attention Inspection", fontsize=12, y=1.005)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def evaluate_model(
    model_path_override: str | Path | None = None,
    config_path: str | Path | None = None,
    splits_dir_override: str | Path | None = None,
    models_dir_override: str | Path | None = None,
    reports_dir_override: str | Path | None = None,
    batch_size_override: int | None = None,
) -> dict[str, Any]:
    """Run rigorous Phase 7 evaluation on validation (calibration) and holdout test splits."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)

    log_file = resolve_path(cfg["logging"]["log_file"])
    setup_logger("agrovision", level=cfg["logging"]["level"], log_file=log_file)

    splits_dir = (
        Path(splits_dir_override)
        if splits_dir_override
        else resolve_path(cfg["paths"]["data_splits"])
    )
    models_dir = (
        Path(models_dir_override)
        if models_dir_override
        else resolve_path(cfg["paths"]["models_dir"])
    )
    reports_dir = (
        Path(reports_dir_override)
        if reports_dir_override
        else resolve_path(cfg["paths"]["reports_dir"])
    )
    reports_dir.mkdir(parents=True, exist_ok=True)

    model_path = (
        Path(model_path_override)
        if model_path_override
        else models_dir / "mobilenetv2_transfer.keras"
    )
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    val_df = pd.read_csv(splits_dir / "val.csv")
    test_df = pd.read_csv(splits_dir / "test.csv")
    class_mapping = json.loads((splits_dir / "class_mapping.json").read_text(encoding="utf-8"))
    idx_to_class: dict[str, str] = class_mapping["idx_to_class"]
    num_classes = int(class_mapping["num_classes"])
    class_names = [idx_to_class[str(i)] for i in range(num_classes)]

    image_size = (int(cfg["data"]["image_size"][0]), int(cfg["data"]["image_size"][1]))
    channels = int(cfg["data"]["channels"])
    batch_size = int(batch_size_override or cfg["data"]["batch_size"])
    eval_cfg = cfg["evaluation"]
    dpi = int(cfg["eda"]["figure_dpi"])

    model = tf.keras.models.load_model(model_path)

    val_ds = build_tf_dataset(
        val_df, image_size=image_size, channels=channels, batch_size=batch_size, is_training=False
    )
    test_ds = build_tf_dataset(
        test_df, image_size=image_size, channels=channels, batch_size=batch_size, is_training=False
    )

    # Fit temperature strictly on validation split, then verify on holdout test split
    val_probs = model.predict(val_ds, verbose=0)
    val_labels = val_df["label_idx"].to_numpy(dtype=np.int32)
    temperature = fit_temperature(val_probs, val_labels)
    val_probs_cal = apply_temperature_scaling(val_probs, temperature)

    ece_bins = int(eval_cfg["ece_bins"])
    ece_val_before, _ = compute_ece(val_probs, val_labels, n_bins=ece_bins)
    ece_val_after, _ = compute_ece(val_probs_cal, val_labels, n_bins=ece_bins)

    test_probs = model.predict(test_ds, verbose=0)
    test_probs_cal = apply_temperature_scaling(test_probs, temperature)
    test_labels = test_df["label_idx"].to_numpy(dtype=np.int32)
    test_preds = np.argmax(test_probs_cal, axis=1)

    ece_test_before, bin_before = compute_ece(test_probs, test_labels, n_bins=ece_bins)
    ece_test_after, bin_after = compute_ece(test_probs_cal, test_labels, n_bins=ece_bins)

    calibration_payload = {
        "model_path": str(model_path),
        "temperature": temperature,
        "ece_bins": ece_bins,
        "ece_val_before": ece_val_before,
        "ece_val_after": ece_val_after,
        "ece_test_before": ece_test_before,
        "ece_test_after": ece_test_after,
    }
    save_calibration_params(calibration_payload, models_dir / "temperature_calibration.json")
    plot_reliability_diagram(
        bin_before,
        bin_after,
        ece_test_before,
        ece_test_after,
        temperature,
        reports_dir / "calibration_reliability.png",
        dpi=dpi,
    )

    # Per-class precision, recall, F1
    report_dict = classification_report(
        test_labels,
        test_preds,
        labels=list(range(num_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    (reports_dir / "classification_report.json").write_text(
        json.dumps(report_dict, indent=2), encoding="utf-8"
    )
    pd.DataFrame(report_dict).T.to_csv(reports_dir / "classification_report.csv")

    _plot_confusion_matrix(
        test_labels,
        test_preds,
        class_names,
        reports_dir / "confusion_matrix.png",
        dpi=dpi,
    )

    # Error analysis
    raw_conf = np.max(test_probs, axis=1)
    cal_conf = np.max(test_probs_cal, axis=1)
    mismatch_mask = test_preds != test_labels

    error_rows = []
    for idx in np.where(mismatch_mask)[0]:
        error_rows.append(
            {
                "filepath": test_df.iloc[idx]["filepath"],
                "true_class": idx_to_class[str(int(test_labels[idx]))],
                "pred_class": idx_to_class[str(int(test_preds[idx]))],
                "raw_confidence": round(float(raw_conf[idx]), 4),
                "calibrated_confidence": round(float(cal_conf[idx]), 4),
            }
        )
    errors_df = pd.DataFrame(
        error_rows,
        columns=["filepath", "true_class", "pred_class", "raw_confidence", "calibrated_confidence"],
    )
    if not errors_df.empty:
        errors_df = errors_df.sort_values(by="calibrated_confidence", ascending=False).reset_index(
            drop=True
        )
    errors_df.to_csv(reports_dir / "error_analysis.csv", index=False)

    _plot_error_analysis_grid(
        errors_df,
        reports_dir / "error_analysis_grid.png",
        image_size=image_size,
        max_items=int(eval_cfg["error_grid_max"]),
        dpi=dpi,
    )
    _plot_gradcam_samples(
        model,
        test_df,
        errors_df,
        idx_to_class,
        image_size=image_size,
        alpha=float(eval_cfg["gradcam_alpha"]),
        n_samples=int(eval_cfg["gradcam_samples"]),
        seed=seed,
        output_path=reports_dir / "gradcam_samples.png",
        dpi=dpi,
    )

    summary = {
        "model_path": str(model_path),
        "test_samples": int(len(test_df)),
        "test_accuracy": round(float(report_dict["accuracy"]), 4),
        "macro_f1": round(float(report_dict["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(report_dict["weighted avg"]["f1-score"]), 4),
        "misclassified_count": int(len(errors_df)),
        "calibration": calibration_payload,
    }
    (reports_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info(
        "Evaluation complete: acc=%.4f | macro_f1=%.4f | errors=%d/%d | T=%.4f | ECE %.4f -> %.4f",
        summary["test_accuracy"],
        summary["macro_f1"],
        summary["misclassified_count"],
        summary["test_samples"],
        temperature,
        ece_test_before,
        ece_test_after,
    )
    return summary


def main() -> None:
    """CLI entrypoint for Phase 7 evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate AgroVision model on holdout test set.")
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Optional path to `.keras` checkpoint (defaults to models/mobilenetv2_transfer.keras).",
    )
    args = parser.parse_args()
    result = evaluate_model(model_path_override=args.model_path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
