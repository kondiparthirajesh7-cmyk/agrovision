"""Hindsight memory retraining with experience replay and holdout promotion gate."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

from src.data.preprocess import build_tf_dataset
from src.evaluation.calibration import fit_temperature, save_calibration_params
from src.inference.predictor import load_inference_bundle
from src.memory.db import (
    get_active_model_version,
    get_connection,
    init_db,
    register_model_version,
)
from src.models.baseline_cnn import compile_classifier
from src.training.callbacks import build_training_callbacks
from src.training.tracker import log_experiment_run
from src.utils.config import load_config, resolve_path
from src.utils.logger import setup_logger
from src.utils.seed import set_global_seed

logger = setup_logger("agrovision.memory.retrain")


def fetch_approved_corrections(
    db_path: str | Path,
    class_to_idx: dict[str, int],
) -> pd.DataFrame:
    """Load only reviewer-approved wrong-prediction corrections with existing image files."""
    with get_connection(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT
                f.prediction_id,
                f.true_label AS class_name,
                f.correction_image_path AS filepath
            FROM feedback f
            WHERE f.is_correct = 0
              AND f.reviewer_status = 'approved'
              AND f.correction_image_path IS NOT NULL;
            """,
            conn,
        )

    if df.empty:
        return pd.DataFrame(columns=["filepath", "class_name", "label_idx", "source"])

    valid_rows = []
    for _, row in df.iterrows():
        path = Path(str(row["filepath"]))
        cls_name = str(row["class_name"])
        if path.is_file() and cls_name in class_to_idx:
            valid_rows.append(
                {
                    "filepath": str(path),
                    "class_name": cls_name,
                    "label_idx": int(class_to_idx[cls_name]),
                    "source": "correction",
                }
            )
    return pd.DataFrame(valid_rows, columns=["filepath", "class_name", "label_idx", "source"])


def build_replay_training_set(
    corrections_df: pd.DataFrame,
    train_df: pd.DataFrame,
    *,
    replay_ratio: float = 2.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Mix approved corrections with a stratified replay sample from original `train.csv`.

    Prevents catastrophic forgetting of existing disease classes while ensuring zero
    contamination from `val.csv` or `test.csv`.
    """
    if corrections_df.empty:
        raise ValueError("Cannot build replay training set without approved corrections.")

    n_corrections = len(corrections_df)
    n_classes = max(1, int(train_df["class_name"].nunique()))
    target_replay = max(n_classes, int(round(n_corrections * float(replay_ratio))))
    target_replay = min(target_replay, len(train_df))

    # Sample proportionally per class so every class keeps representation in replay.
    per_class_quota = max(1, target_replay // n_classes)
    replay_parts = []
    for _, group in train_df.groupby("class_name"):
        take = min(len(group), per_class_quota)
        replay_parts.append(group.sample(n=take, random_state=seed))

    replay_df = pd.concat(replay_parts, ignore_index=False)
    if len(replay_df) < target_replay:
        remaining_pool = train_df.drop(replay_df.index, errors="ignore")
        need = min(len(remaining_pool), target_replay - len(replay_df))
        if need > 0:
            replay_df = pd.concat(
                [replay_df, remaining_pool.sample(n=need, random_state=seed)],
                ignore_index=False,
            )
    replay_df = replay_df.reset_index(drop=True)

    replay_clean = replay_df[["filepath", "class_name", "label_idx"]].copy()
    replay_clean["source"] = "replay"

    corr_clean = corrections_df[["filepath", "class_name", "label_idx"]].copy()
    corr_clean["source"] = "correction"

    combined = pd.concat([corr_clean, replay_clean], ignore_index=True)
    combined = combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    logger.info(
        "Built replay training mix: %d approved corrections + %d original train replay = %d total.",
        len(corr_clean),
        len(replay_clean),
        len(combined),
    )
    return combined


def _freeze_batchnorm_layers(model: tf.keras.Model) -> None:
    """Keep all BatchNormalization layers frozen during small-batch replay fine-tuning."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        elif isinstance(layer, tf.keras.Model):
            _freeze_batchnorm_layers(layer)


def _evaluate_on_split(
    model: tf.keras.Model,
    split_df: pd.DataFrame,
    image_size: tuple[int, int],
    channels: int,
    batch_size: int,
) -> tuple[dict[str, float], np.ndarray]:
    """Compute loss, accuracy, macro-F1, and predicted probability matrix on a split."""
    ds = build_tf_dataset(
        split_df,
        image_size=image_size,
        channels=channels,
        batch_size=batch_size,
        is_training=False,
    )
    eval_dict = model.evaluate(ds, verbose=0, return_dict=True)
    probs = model.predict(ds, verbose=0)
    y_true = split_df["label_idx"].to_numpy(dtype=np.int32)
    y_pred = np.argmax(probs, axis=1)

    metrics = {
        "loss": round(float(eval_dict["loss"]), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }
    return metrics, probs


def should_promote_candidate(
    active_metrics: dict[str, float],
    candidate_metrics: dict[str, float],
) -> bool:
    """Return True strictly when candidate improves holdout macro-F1 or ties F1/acc with lower loss."""
    cand_f1 = candidate_metrics["macro_f1"]
    act_f1 = active_metrics["macro_f1"]
    if cand_f1 > act_f1:
        return True
    if cand_f1 < act_f1:
        return False

    cand_acc = candidate_metrics["accuracy"]
    act_acc = active_metrics["accuracy"]
    if cand_acc > act_acc:
        return True
    if cand_acc < act_acc:
        return False

    return candidate_metrics["loss"] < active_metrics["loss"]


def retrain_from_feedback(
    config_path: str | Path | None = None,
    *,
    force: bool = False,
    db_path_override: str | Path | None = None,
    splits_dir_override: str | Path | None = None,
    models_dir_override: str | Path | None = None,
    reports_dir_override: str | Path | None = None,
    epochs_override: int | None = None,
    batch_size_override: int | None = None,
) -> dict[str, Any]:
    """Fine-tune the active model on approved corrections + replay and gate promotion on holdout test."""
    cfg = load_config(config_path)
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)

    log_file = resolve_path(cfg["logging"]["log_file"])
    setup_logger("agrovision", level=cfg["logging"]["level"], log_file=log_file)

    db_path = Path(db_path_override) if db_path_override else resolve_path(cfg["paths"]["db_path"])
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
    versions_dir = models_dir / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)

    init_db(db_path)
    mem_cfg = cfg["memory"]

    class_mapping = json.loads((splits_dir / "class_mapping.json").read_text(encoding="utf-8"))
    class_to_idx: dict[str, int] = {k: int(v) for k, v in class_mapping["class_to_idx"].items()}
    corrections_df = fetch_approved_corrections(db_path, class_to_idx)

    min_required = int(mem_cfg["min_approved_corrections"])
    if not force and len(corrections_df) < min_required:
        logger.info(
            "Skipping retrain: %d approved corrections < min_approved_corrections (%d).",
            len(corrections_df),
            min_required,
        )
        return {
            "status": "skipped_insufficient_corrections",
            "approved_corrections": int(len(corrections_df)),
            "min_required": min_required,
            "promoted": False,
        }
    if corrections_df.empty:
        raise ValueError("No approved corrections available for retraining even with force=True.")

    train_df = pd.read_csv(splits_dir / "train.csv")
    val_df = pd.read_csv(splits_dir / "val.csv")
    test_df = pd.read_csv(splits_dir / "test.csv")

    active_row = get_active_model_version(db_path)
    active_ckpt = (
        Path(active_row["checkpoint_path"])
        if active_row and Path(active_row["checkpoint_path"]).is_file()
        else models_dir / "mobilenetv2_transfer.keras"
    )
    if not active_ckpt.is_file():
        raise FileNotFoundError(f"Active model checkpoint not found: {active_ckpt}")

    if active_row is None:
        register_model_version(
            db_path,
            version_id="v1.0-mobilenetv2",
            model_name="mobilenetv2_transfer",
            checkpoint_path=active_ckpt,
            set_active=True,
            notes="Baseline active checkpoint prior to hindsight retraining",
        )

    image_size = (int(cfg["data"]["image_size"][0]), int(cfg["data"]["image_size"][1]))
    channels = int(cfg["data"]["channels"])
    batch_size = int(batch_size_override or cfg["data"]["batch_size"])

    active_model = tf.keras.models.load_model(active_ckpt)
    active_test_metrics, _ = _evaluate_on_split(
        active_model, test_df, image_size, channels, batch_size
    )

    mixed_train_df = build_replay_training_set(
        corrections_df,
        train_df,
        replay_ratio=float(mem_cfg["replay_ratio"]),
        seed=seed,
    )
    mixed_ds = build_tf_dataset(
        mixed_train_df,
        image_size=image_size,
        channels=channels,
        batch_size=batch_size,
        is_training=True,
        seed=seed,
        shuffle_buffer_size=int(cfg["data"]["shuffle_buffer_size"]),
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

    version_id = f"v_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    candidate_ckpt = versions_dir / f"{version_id}.keras"
    retrain_csv = reports_dir / f"retrain_history_{version_id}.csv"

    candidate_model = tf.keras.models.load_model(active_ckpt)
    _freeze_batchnorm_layers(candidate_model)
    retrain_lr = float(mem_cfg["retrain_learning_rate"])
    compile_classifier(candidate_model, learning_rate=retrain_lr)

    retrain_epochs = int(epochs_override or mem_cfg["retrain_epochs"])
    callbacks = build_training_callbacks(
        checkpoint_path=candidate_ckpt,
        history_csv_path=retrain_csv,
        early_stopping_patience=int(cfg["training"]["early_stopping_patience"]),
        reduce_lr_patience=int(cfg["training"]["reduce_lr_patience"]),
        reduce_lr_factor=float(cfg["training"]["reduce_lr_factor"]),
    )

    start_time = time.perf_counter()
    candidate_model.fit(
        mixed_ds,
        validation_data=val_ds,
        epochs=retrain_epochs,
        callbacks=callbacks,
        verbose=1,
    )
    elapsed_sec = round(time.perf_counter() - start_time, 2)

    best_candidate = tf.keras.models.load_model(candidate_ckpt)
    val_metrics, val_probs = _evaluate_on_split(
        best_candidate, val_df, image_size, channels, batch_size
    )
    cand_test_metrics, _ = _evaluate_on_split(
        best_candidate, test_df, image_size, channels, batch_size
    )

    temperature = fit_temperature(val_probs, val_df["label_idx"].to_numpy(dtype=np.int32))
    promoted = should_promote_candidate(active_test_metrics, cand_test_metrics)

    register_model_version(
        db_path,
        version_id=version_id,
        model_name="mobilenetv2_hindsight",
        checkpoint_path=candidate_ckpt,
        temperature=temperature,
        val_accuracy=val_metrics["accuracy"],
        test_accuracy=cand_test_metrics["accuracy"],
        macro_f1=cand_test_metrics["macro_f1"],
        set_active=promoted,
        notes=(
            f"Promoted after {len(corrections_df)} corrections + replay"
            if promoted
            else f"Rejected by holdout gate (cand_f1={cand_test_metrics['macro_f1']} vs active_f1={active_test_metrics['macro_f1']})"
        ),
    )

    if promoted:
        save_calibration_params(
            {
                "model_path": str(candidate_ckpt),
                "version_id": version_id,
                "temperature": temperature,
            },
            models_dir / "temperature_calibration.json",
        )
        load_inference_bundle.cache_clear()
        logger.info("PROMOTED new model '%s' (test_macro_f1 %.4f -> %.4f).", version_id, active_test_metrics["macro_f1"], cand_test_metrics["macro_f1"])
    else:
        logger.warning(
            "REJECTED candidate '%s' (test_macro_f1 %.4f <= active %.4f); active model retained.",
            version_id,
            cand_test_metrics["macro_f1"],
            active_test_metrics["macro_f1"],
        )

    log_experiment_run(
        {
            "run_id": version_id,
            "model_name": "mobilenetv2_hindsight",
            "num_classes": int(class_mapping["num_classes"]),
            "seed": seed,
            "image_size": f"{image_size[0]}x{image_size[1]}",
            "batch_size": batch_size,
            "learning_rate": retrain_lr,
            "epochs_completed": retrain_epochs,
            "used_class_weights": False,
            "total_params": int(best_candidate.count_params()),
            "best_val_loss": val_metrics["loss"],
            "best_val_accuracy": val_metrics["accuracy"],
            "test_loss": cand_test_metrics["loss"],
            "test_accuracy": cand_test_metrics["accuracy"],
            "test_macro_f1": cand_test_metrics["macro_f1"],
            "training_time_sec": elapsed_sec,
            "checkpoint_path": str(candidate_ckpt),
        },
        experiments_csv=reports_dir / "experiments.csv",
    )

    summary = {
        "status": "promoted" if promoted else "rejected_no_improvement",
        "version_id": version_id,
        "promoted": promoted,
        "approved_corrections": int(len(corrections_df)),
        "replay_mix_total": int(len(mixed_train_df)),
        "temperature": temperature,
        "active_test_metrics": active_test_metrics,
        "candidate_test_metrics": cand_test_metrics,
        "candidate_checkpoint": str(candidate_ckpt),
        "training_time_sec": elapsed_sec,
    }
    (reports_dir / "retrain_latest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    """CLI entrypoint for hindsight retraining."""
    parser = argparse.ArgumentParser(description="Retrain AgroVision on approved user corrections.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Run retraining even if fewer than `min_approved_corrections` are present.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override.")
    args = parser.parse_args()

    result = retrain_from_feedback(force=args.force, epochs_override=args.epochs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
