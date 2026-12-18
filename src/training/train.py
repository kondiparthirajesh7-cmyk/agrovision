"""Training entrypoints and learning curve visualization for AgroVision."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.preprocess import build_tf_dataset
from src.models.baseline_cnn import build_baseline_cnn, compile_classifier
from src.models.transfer_model import (
    build_mobilenetv2_classifier,
    compute_balanced_class_weights,
    unfreeze_backbone_for_finetuning,
)
from src.training.callbacks import build_training_callbacks
from src.training.tracker import log_experiment_run
from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_logger
from src.utils.seed import set_global_seed

logger = setup_logger("agrovision.training.train")


def plot_learning_curves(
    history_dict: dict[str, list[float]],
    output_path: str | Path,
    title: str = "Baseline CNN Learning Curves",
    dpi: int = 150,
    finetune_start_epoch: int | None = None,
) -> Path:
    """Plot training vs validation loss and accuracy curves to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history_dict.get("loss", [])) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history_dict.get("loss", []), marker="o", label="Train Loss")
    if "val_loss" in history_dict:
        axes[0].plot(epochs, history_dict["val_loss"], marker="s", label="Val Loss")
    if finetune_start_epoch is not None:
        axes[0].axvline(
            x=finetune_start_epoch,
            color="crimson",
            linestyle="--",
            label="Fine-tune Start",
        )
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Sparse Categorical Crossentropy")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(epochs, history_dict.get("accuracy", []), marker="o", label="Train Accuracy")
    if "val_accuracy" in history_dict:
        axes[1].plot(epochs, history_dict["val_accuracy"], marker="s", label="Val Accuracy")
    if finetune_start_epoch is not None:
        axes[1].axvline(
            x=finetune_start_epoch,
            color="crimson",
            linestyle="--",
            label="Fine-tune Start",
        )
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return out


def _load_split_artifacts(splits_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load train/val CSVs and class mapping JSON from `splits_dir`."""
    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    mapping_path = splits_dir / "class_mapping.json"

    for required in (train_csv, val_csv, mapping_path):
        if not required.is_file():
            raise FileNotFoundError(
                f"Required Phase 3 split artifact missing: {required}. "
                "Run `python -m src.data.split` first."
            )

    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    class_mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    return train_df, val_df, class_mapping


def _resolve_run_dirs(
    splits_dir_override: str | Path | None,
    models_dir_override: str | Path | None,
    reports_dir_override: str | Path | None,
    cfg: dict[str, Any],
) -> tuple[Path, Path, Path]:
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
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    return splits_dir, models_dir, reports_dir


def train_baseline(
    config_path: str | Path | None = None,
    splits_dir_override: str | Path | None = None,
    models_dir_override: str | Path | None = None,
    reports_dir_override: str | Path | None = None,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
) -> dict[str, Any]:
    """Train the 3-block baseline CNN and save checkpoint, curves, and summary."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)

    log_file = resolve_path(cfg["logging"]["log_file"])
    setup_logger("agrovision", level=cfg["logging"]["level"], log_file=log_file)

    splits_dir, models_dir, reports_dir = _resolve_run_dirs(
        splits_dir_override, models_dir_override, reports_dir_override, cfg
    )
    train_df, val_df, class_mapping = _load_split_artifacts(splits_dir)
    num_classes = int(class_mapping["num_classes"])

    image_size = (int(cfg["data"]["image_size"][0]), int(cfg["data"]["image_size"][1]))
    channels = int(cfg["data"]["channels"])
    batch_size = int(batch_size_override or cfg["data"]["batch_size"])
    shuffle_buffer = int(cfg["data"]["shuffle_buffer_size"])

    train_ds = build_tf_dataset(
        train_df,
        image_size=image_size,
        channels=channels,
        batch_size=batch_size,
        is_training=True,
        seed=seed,
        shuffle_buffer_size=shuffle_buffer,
        aug_cfg=cfg.get("augmentation"),
    )
    val_ds = build_tf_dataset(
        val_df,
        image_size=image_size,
        channels=channels,
        batch_size=batch_size,
        is_training=False,
        seed=seed,
    )

    model_cfg = cfg["model"]["baseline"]
    train_cfg = cfg["training"]

    model = build_baseline_cnn(
        input_shape=(image_size[0], image_size[1], channels),
        num_classes=num_classes,
        conv_filters=model_cfg["conv_filters"],
        kernel_size=int(model_cfg["kernel_size"]),
        dense_units=int(model_cfg["dense_units"]),
        dropout_rate=float(model_cfg["dropout_rate"]),
    )
    compile_classifier(model, learning_rate=float(train_cfg["learning_rate_baseline"]))

    checkpoint_path = models_dir / "baseline_cnn.keras"
    history_csv_path = reports_dir / "baseline_history.csv"
    callbacks = build_training_callbacks(
        checkpoint_path=checkpoint_path,
        history_csv_path=history_csv_path,
        early_stopping_patience=int(train_cfg["early_stopping_patience"]),
        reduce_lr_patience=int(train_cfg["reduce_lr_patience"]),
        reduce_lr_factor=float(train_cfg["reduce_lr_factor"]),
    )

    epochs = int(epochs_override or train_cfg["epochs_baseline"])
    logger.info(
        "Starting Baseline CNN training: %d train, %d val, %d classes, %d epochs.",
        len(train_df),
        len(val_df),
        num_classes,
        epochs,
    )

    start_time = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )
    elapsed_sec = round(time.perf_counter() - start_time, 2)

    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    curves_path = plot_learning_curves(
        hist_dict,
        output_path=reports_dir / "baseline_learning_curves.png",
        title="AgroVision - Baseline CNN (3 Conv Blocks)",
        dpi=int(cfg["eda"]["figure_dpi"]),
    )

    val_losses = hist_dict.get("val_loss", [])
    best_epoch_idx = int(min(range(len(val_losses)), key=lambda i: val_losses[i])) if val_losses else 0

    summary: dict[str, Any] = {
        "model_name": "baseline_cnn",
        "num_classes": num_classes,
        "total_params": int(model.count_params()),
        "epochs_configured": epochs,
        "epochs_completed": len(hist_dict.get("loss", [])),
        "best_epoch": best_epoch_idx + 1,
        "best_val_loss": float(hist_dict["val_loss"][best_epoch_idx]) if val_losses else None,
        "best_val_accuracy": (
            float(hist_dict["val_accuracy"][best_epoch_idx])
            if "val_accuracy" in hist_dict and val_losses
            else None
        ),
        "final_train_accuracy": float(hist_dict["accuracy"][-1]) if "accuracy" in hist_dict else None,
        "training_time_sec": elapsed_sec,
        "checkpoint_path": str(checkpoint_path),
        "history_csv_path": str(history_csv_path),
        "learning_curves_path": str(curves_path),
    }

    summary_path = reports_dir / "baseline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log_experiment_run(
        {
            "model_name": "baseline_cnn",
            "num_classes": num_classes,
            "seed": seed,
            "image_size": f"{image_size[0]}x{image_size[1]}",
            "batch_size": batch_size,
            "learning_rate": float(train_cfg["learning_rate_baseline"]),
            "epochs_completed": summary["epochs_completed"],
            "used_class_weights": False,
            "total_params": summary["total_params"],
            "best_val_loss": summary["best_val_loss"],
            "best_val_accuracy": summary["best_val_accuracy"],
            "training_time_sec": elapsed_sec,
            "checkpoint_path": str(checkpoint_path),
        },
        experiments_csv=reports_dir / "experiments.csv",
    )
    logger.info(
        "Baseline training complete in %.2fs | best_epoch=%d | best_val_acc=%.4f",
        elapsed_sec,
        summary["best_epoch"],
        summary["best_val_accuracy"] or 0.0,
    )
    return summary


def train_transfer(
    config_path: str | Path | None = None,
    splits_dir_override: str | Path | None = None,
    models_dir_override: str | Path | None = None,
    reports_dir_override: str | Path | None = None,
    head_epochs_override: int | None = None,
    finetune_epochs_override: int | None = None,
    batch_size_override: int | None = None,
    weights_override: str | None = "USE_CONFIG",
) -> dict[str, Any]:
    """Train MobileNetV2 in two stages (frozen head warmup -> fine-tuning) with class weights."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)

    log_file = resolve_path(cfg["logging"]["log_file"])
    setup_logger("agrovision", level=cfg["logging"]["level"], log_file=log_file)

    splits_dir, models_dir, reports_dir = _resolve_run_dirs(
        splits_dir_override, models_dir_override, reports_dir_override, cfg
    )
    train_df, val_df, class_mapping = _load_split_artifacts(splits_dir)
    num_classes = int(class_mapping["num_classes"])

    image_size = (int(cfg["data"]["image_size"][0]), int(cfg["data"]["image_size"][1]))
    channels = int(cfg["data"]["channels"])
    batch_size = int(batch_size_override or cfg["data"]["batch_size"])
    shuffle_buffer = int(cfg["data"]["shuffle_buffer_size"])

    train_ds = build_tf_dataset(
        train_df,
        image_size=image_size,
        channels=channels,
        batch_size=batch_size,
        is_training=True,
        seed=seed,
        shuffle_buffer_size=shuffle_buffer,
        aug_cfg=cfg.get("augmentation"),
    )
    val_ds = build_tf_dataset(
        val_df,
        image_size=image_size,
        channels=channels,
        batch_size=batch_size,
        is_training=False,
        seed=seed,
    )

    transfer_cfg = cfg["model"]["transfer"]
    train_cfg = cfg["training"]
    weights = transfer_cfg["weights"] if weights_override == "USE_CONFIG" else weights_override

    class_weights = (
        compute_balanced_class_weights(train_df["label_idx"].to_numpy())
        if bool(transfer_cfg.get("use_class_weights", True))
        else None
    )

    model = build_mobilenetv2_classifier(
        input_shape=(image_size[0], image_size[1], channels),
        num_classes=num_classes,
        weights=weights,
        dense_units=int(transfer_cfg["dense_units"]),
        dropout_rate=float(transfer_cfg["dropout_rate"]),
    )

    head_checkpoint_path = models_dir / "mobilenetv2_head.keras"
    checkpoint_path = models_dir / "mobilenetv2_transfer.keras"
    head_csv_path = reports_dir / "transfer_head_history.csv"
    finetune_csv_path = reports_dir / "transfer_finetune_history.csv"

    head_epochs = int(head_epochs_override or train_cfg["epochs_transfer_head"])
    finetune_epochs = int(finetune_epochs_override or train_cfg["epochs_transfer_finetune"])

    start_time = time.perf_counter()

    # Stage 1: Train classification head with frozen MobileNetV2 backbone
    compile_classifier(model, learning_rate=float(train_cfg["learning_rate_transfer_head"]))
    logger.info("Transfer Stage 1 (frozen head): %d epochs.", head_epochs)
    head_callbacks = build_training_callbacks(
        checkpoint_path=head_checkpoint_path,
        history_csv_path=head_csv_path,
        early_stopping_patience=int(train_cfg["early_stopping_patience"]),
        reduce_lr_patience=int(train_cfg["reduce_lr_patience"]),
        reduce_lr_factor=float(train_cfg["reduce_lr_factor"]),
    )
    head_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=head_epochs,
        class_weight=class_weights,
        callbacks=head_callbacks,
        verbose=1,
    )

    # Stage 2: Unfreeze top backbone layers (keeping BatchNorm frozen) & fine-tune at low LR
    unfrozen_layers = unfreeze_backbone_for_finetuning(
        model,
        unfreeze_last_n_layers=int(transfer_cfg["unfreeze_last_n_layers"]),
    )
    compile_classifier(model, learning_rate=float(train_cfg["learning_rate_transfer_finetune"]))
    logger.info("Transfer Stage 2 (fine-tuning %d layers): %d epochs.", unfrozen_layers, finetune_epochs)
    finetune_callbacks = build_training_callbacks(
        checkpoint_path=checkpoint_path,
        history_csv_path=finetune_csv_path,
        early_stopping_patience=int(train_cfg["early_stopping_patience"]),
        reduce_lr_patience=int(train_cfg["reduce_lr_patience"]),
        reduce_lr_factor=float(train_cfg["reduce_lr_factor"]),
    )
    finetune_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=finetune_epochs,
        class_weight=class_weights,
        callbacks=finetune_callbacks,
        verbose=1,
    )

    best_head_loss = min(head_history.history.get("val_loss", [float("inf")]))
    best_ft_loss = min(finetune_history.history.get("val_loss", [float("inf")]))
    if best_head_loss < best_ft_loss and head_checkpoint_path.is_file():
        logger.warning(
            "Stage 1 head val_loss (%.4f) outperformed fine-tuning (%.4f); promoting Stage 1 checkpoint.",
            best_head_loss,
            best_ft_loss,
        )
        shutil.copy2(head_checkpoint_path, checkpoint_path)

    elapsed_sec = round(time.perf_counter() - start_time, 2)

    combined_hist: dict[str, list[float]] = {}
    for key in ("loss", "accuracy", "val_loss", "val_accuracy"):
        combined_hist[key] = [
            float(v) for v in head_history.history.get(key, [])
        ] + [
            float(v) for v in finetune_history.history.get(key, [])
        ]

    head_completed = len(head_history.history.get("loss", []))
    curves_path = plot_learning_curves(
        combined_hist,
        output_path=reports_dir / "transfer_learning_curves.png",
        title="AgroVision - MobileNetV2 Transfer Learning (Head + Fine-Tune)",
        dpi=int(cfg["eda"]["figure_dpi"]),
        finetune_start_epoch=head_completed + 1,
    )

    val_losses = combined_hist.get("val_loss", [])
    best_epoch_idx = int(min(range(len(val_losses)), key=lambda i: val_losses[i])) if val_losses else 0

    summary: dict[str, Any] = {
        "model_name": "mobilenetv2_transfer",
        "backbone": transfer_cfg["backbone"],
        "weights": weights,
        "num_classes": num_classes,
        "total_params": int(model.count_params()),
        "unfrozen_backbone_layers": unfrozen_layers,
        "used_class_weights": class_weights is not None,
        "head_epochs_completed": head_completed,
        "finetune_epochs_completed": len(finetune_history.history.get("loss", [])),
        "best_epoch_overall": best_epoch_idx + 1,
        "best_val_loss": float(combined_hist["val_loss"][best_epoch_idx]) if val_losses else None,
        "best_val_accuracy": (
            float(combined_hist["val_accuracy"][best_epoch_idx])
            if "val_accuracy" in combined_hist and val_losses
            else None
        ),
        "final_train_accuracy": (
            float(combined_hist["accuracy"][-1]) if combined_hist.get("accuracy") else None
        ),
        "training_time_sec": elapsed_sec,
        "checkpoint_path": str(checkpoint_path),
        "learning_curves_path": str(curves_path),
    }

    summary_path = reports_dir / "transfer_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log_experiment_run(
        {
            "model_name": "mobilenetv2_transfer",
            "num_classes": num_classes,
            "seed": seed,
            "image_size": f"{image_size[0]}x{image_size[1]}",
            "batch_size": batch_size,
            "learning_rate": float(train_cfg["learning_rate_transfer_finetune"]),
            "epochs_completed": (
                summary["head_epochs_completed"] + summary["finetune_epochs_completed"]
            ),
            "used_class_weights": summary["used_class_weights"],
            "total_params": summary["total_params"],
            "best_val_loss": summary["best_val_loss"],
            "best_val_accuracy": summary["best_val_accuracy"],
            "training_time_sec": elapsed_sec,
            "checkpoint_path": str(checkpoint_path),
        },
        experiments_csv=reports_dir / "experiments.csv",
    )
    logger.info(
        "Transfer training complete in %.2fs | best_epoch=%d | best_val_acc=%.4f",
        elapsed_sec,
        summary["best_epoch_overall"],
        summary["best_val_accuracy"] or 0.0,
    )
    return summary


def main() -> None:
    """CLI entrypoint for model training."""
    parser = argparse.ArgumentParser(description="Train AgroVision models.")
    parser.add_argument(
        "--model",
        choices=["baseline", "transfer"],
        default="baseline",
        help="Model architecture to train.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override.")
    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=None,
        help="Optional fine-tuning epoch override for transfer learning.",
    )
    args = parser.parse_args()

    if args.model == "baseline":
        result = train_baseline(epochs_override=args.epochs)
    else:
        result = train_transfer(
            head_epochs_override=args.epochs,
            finetune_epochs_override=args.finetune_epochs,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
