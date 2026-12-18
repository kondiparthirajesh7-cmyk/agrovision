"""CSV-backed experiment tracking and baseline-vs-transfer model comparison."""

from __future__ import annotations

import json
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.preprocess import build_tf_dataset
from src.utils.config import get_project_root, load_config, resolve_path
from src.utils.logger import setup_logger
from src.utils.seed import set_global_seed

logger = setup_logger("agrovision.training.tracker")

EXPERIMENT_COLUMNS = [
    "run_id",
    "timestamp_utc",
    "git_commit",
    "model_name",
    "num_classes",
    "seed",
    "image_size",
    "batch_size",
    "learning_rate",
    "epochs_completed",
    "used_class_weights",
    "total_params",
    "best_val_loss",
    "best_val_accuracy",
    "test_loss",
    "test_accuracy",
    "test_macro_f1",
    "test_weighted_f1",
    "training_time_sec",
    "checkpoint_path",
]


def get_git_commit_short() -> str:
    """Return the current short Git commit hash, or 'nogit' if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=get_project_root(),
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return proc.stdout.strip() or "nogit"
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return "nogit"


def log_experiment_run(
    run_record: dict[str, Any],
    experiments_csv: str | Path,
) -> Path:
    """Append a standardized training or evaluation run row to `experiments_csv`.

    Args:
        run_record: Dictionary of parameters and metrics for the run.
        experiments_csv: Path to the experiment tracking CSV file.

    Returns:
        Path to the updated CSV file.
    """
    csv_path = Path(experiments_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    enriched = {col: run_record.get(col) for col in EXPERIMENT_COLUMNS}
    enriched["run_id"] = enriched["run_id"] or uuid.uuid4().hex[:8]
    enriched["timestamp_utc"] = enriched["timestamp_utc"] or datetime.now(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    enriched["git_commit"] = enriched["git_commit"] or get_git_commit_short()

    new_row = pd.DataFrame([enriched], columns=EXPERIMENT_COLUMNS)
    if csv_path.is_file() and csv_path.stat().st_size > 0:
        existing = pd.read_csv(csv_path)
        combined = pd.concat([existing, new_row], ignore_index=True)
    else:
        combined = new_row

    combined.to_csv(csv_path, index=False)
    logger.info("Logged run %s (%s) to %s.", enriched["run_id"], enriched["model_name"], csv_path)
    return csv_path


def _evaluate_checkpoint_on_split(
    model_path: Path,
    split_df: pd.DataFrame,
    image_size: tuple[int, int],
    channels: int,
    batch_size: int,
) -> dict[str, Any]:
    """Load a saved `.keras` checkpoint and compute loss, accuracy, F1, and latency."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    model = tf.keras.models.load_model(model_path)
    ds = build_tf_dataset(
        split_df,
        image_size=image_size,
        channels=channels,
        batch_size=batch_size,
        is_training=False,
    )

    eval_result = model.evaluate(ds, verbose=0, return_dict=True)
    start = time.perf_counter()
    probs = model.predict(ds, verbose=0)
    pred_elapsed_ms = (time.perf_counter() - start) * 1000.0

    y_true = split_df["label_idx"].to_numpy(dtype=np.int32)
    y_pred = np.argmax(probs, axis=1)

    n_samples = max(1, len(split_df))
    return {
        "loss": round(float(eval_result["loss"]), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "total_params": int(model.count_params()),
        "model_size_mb": round(model_path.stat().st_size / (1024.0 * 1024.0), 2),
        "avg_latency_ms": round(pred_elapsed_ms / n_samples, 2),
    }


def _plot_comparison_chart(
    comparison_df: pd.DataFrame,
    output_path: Path,
    dpi: int = 150,
) -> Path:
    """Save a grouped bar chart comparing candidate models on test accuracy & macro-F1."""
    models = comparison_df["model_name"].tolist()
    test_acc = comparison_df["test_accuracy"].tolist()
    test_f1 = comparison_df["test_macro_f1"].tolist()

    x = np.arange(len(models))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars_acc = ax.bar(x - width / 2, test_acc, width, label="Test Accuracy", color="#1976d2")
    bars_f1 = ax.bar(x + width / 2, test_f1, width, label="Test Macro-F1", color="#2e7d32")

    ax.set_ylabel("Score")
    ax.set_title("AgroVision - Baseline CNN vs MobileNetV2 (Holdout Test Set)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0.0, 1.12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    for bar in list(bars_acc) + list(bars_f1):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.015,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def compare_models(
    config_path: str | Path | None = None,
    splits_dir_override: str | Path | None = None,
    models_dir_override: str | Path | None = None,
    reports_dir_override: str | Path | None = None,
    experiments_csv_override: str | Path | None = None,
    batch_size_override: int | None = None,
) -> pd.DataFrame:
    """Evaluate baseline & transfer checkpoints on val/test and build comparison artifacts.

    Writes `model_comparison.csv`, `model_comparison.md`, `model_comparison.png`,
    and logs both evaluated models to `experiments.csv`.
    """
    cfg = load_config(config_path)
    set_global_seed(int(cfg["project"]["seed"]))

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
    experiments_csv = (
        Path(experiments_csv_override)
        if experiments_csv_override
        else resolve_path(cfg["paths"]["experiments_csv"])
    )
    reports_dir.mkdir(parents=True, exist_ok=True)

    val_df = pd.read_csv(splits_dir / "val.csv")
    test_df = pd.read_csv(splits_dir / "test.csv")
    class_mapping = json.loads((splits_dir / "class_mapping.json").read_text(encoding="utf-8"))

    image_size = (int(cfg["data"]["image_size"][0]), int(cfg["data"]["image_size"][1]))
    channels = int(cfg["data"]["channels"])
    batch_size = int(batch_size_override or cfg["data"]["batch_size"])

    candidates = [
        ("baseline_cnn", models_dir / "baseline_cnn.keras", reports_dir / "baseline_summary.json"),
        (
            "mobilenetv2_transfer",
            models_dir / "mobilenetv2_transfer.keras",
            reports_dir / "transfer_summary.json",
        ),
    ]

    rows: list[dict[str, Any]] = []
    for model_name, ckpt_path, summary_path in candidates:
        if not ckpt_path.is_file():
            logger.warning("Skipping '%s'; checkpoint not found at %s.", model_name, ckpt_path)
            continue

        train_meta: dict[str, Any] = {}
        if summary_path.is_file():
            train_meta = json.loads(summary_path.read_text(encoding="utf-8"))

        val_metrics = _evaluate_checkpoint_on_split(
            ckpt_path, val_df, image_size, channels, batch_size
        )
        test_metrics = _evaluate_checkpoint_on_split(
            ckpt_path, test_df, image_size, channels, batch_size
        )

        row = {
            "model_name": model_name,
            "total_params": test_metrics["total_params"],
            "model_size_mb": test_metrics["model_size_mb"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
            "test_macro_f1": test_metrics["macro_f1"],
            "test_weighted_f1": test_metrics["weighted_f1"],
            "avg_latency_ms": test_metrics["avg_latency_ms"],
            "training_time_sec": train_meta.get("training_time_sec"),
        }
        rows.append(row)

        log_experiment_run(
            {
                "model_name": model_name,
                "num_classes": int(class_mapping["num_classes"]),
                "seed": int(cfg["project"]["seed"]),
                "image_size": f"{image_size[0]}x{image_size[1]}",
                "batch_size": batch_size,
                "learning_rate": (
                    cfg["training"]["learning_rate_baseline"]
                    if model_name == "baseline_cnn"
                    else cfg["training"]["learning_rate_transfer_finetune"]
                ),
                "epochs_completed": train_meta.get("epochs_completed")
                or (
                    (train_meta.get("head_epochs_completed") or 0)
                    + (train_meta.get("finetune_epochs_completed") or 0)
                ),
                "used_class_weights": train_meta.get("used_class_weights", False),
                "total_params": test_metrics["total_params"],
                "best_val_loss": val_metrics["loss"],
                "best_val_accuracy": val_metrics["accuracy"],
                "test_loss": test_metrics["loss"],
                "test_accuracy": test_metrics["accuracy"],
                "test_macro_f1": test_metrics["macro_f1"],
                "test_weighted_f1": test_metrics["weighted_f1"],
                "training_time_sec": train_meta.get("training_time_sec"),
                "checkpoint_path": str(ckpt_path),
            },
            experiments_csv=experiments_csv,
        )

    if not rows:
        raise FileNotFoundError(
            f"No trained checkpoints found in {models_dir}. Train baseline and transfer models first."
        )

    comparison_df = pd.DataFrame(rows)
    comparison_csv = reports_dir / "model_comparison.csv"
    comparison_df.to_csv(comparison_csv, index=False)

    md_lines = [
        "# AgroVision Model Comparison (Holdout Test Set)",
        "",
        "| Model | Params | Size (MB) | Val Acc | Test Loss | Test Acc | Test Macro-F1 | Latency (ms/img) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['model_name']}` | {r['total_params']:,} | {r['model_size_mb']:.2f} | "
            f"{r['val_accuracy']:.4f} | {r['test_loss']:.4f} | {r['test_accuracy']:.4f} | "
            f"{r['test_macro_f1']:.4f} | {r['avg_latency_ms']:.2f} |"
        )
    comparison_md = reports_dir / "model_comparison.md"
    comparison_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    _plot_comparison_chart(
        comparison_df,
        output_path=reports_dir / "model_comparison.png",
        dpi=int(cfg["eda"]["figure_dpi"]),
    )
    logger.info("Model comparison saved to %s and %s.", comparison_csv, comparison_md)
    return comparison_df


if __name__ == "__main__":
    df_out = compare_models()
    print(df_out.to_string(index=False))
