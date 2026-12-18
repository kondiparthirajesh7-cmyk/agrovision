"""Unit tests for Phase 3 leakage-free splits, OpenCV preprocessing, and tf.data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

from src.data.preprocess import (
    build_tf_dataset,
    preprocess_image_from_bytes,
    preprocess_image_from_path,
)
from src.data.split import create_splits, deduplicate_records


def _create_split_test_dataset(root: Path) -> Path:
    """Create a synthetic dataset containing duplicates across files and 2 classes."""
    for class_name, base_rgb in [
        ("Tomato___healthy", (20, 180, 30)),
        ("Tomato___Late_blight", (170, 50, 20)),
    ]:
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(10):
            color = (base_rgb[0] + idx, base_rgb[1], base_rgb[2] + idx)
            Image.new("RGB", (256, 256), color=color).save(
                class_dir / f"img_{idx}.png", format="PNG"
            )

    # Exact duplicate of img_0.png inside Tomato___healthy (same bytes -> same MD5)
    src_bytes = (root / "Tomato___healthy" / "img_0.png").read_bytes()
    (root / "Tomato___healthy" / "img_0_dup.png").write_bytes(src_bytes)
    return root


def test_deduplicate_records_removes_within_and_cross_class_duplicates() -> None:
    """Exact duplicates and cross-class MD5 collisions are cleanly removed."""
    df = pd.DataFrame(
        [
            {"filepath": "a1.jpg", "class_name": "Tomato___healthy", "md5": "hash1"},
            {"filepath": "a2.jpg", "class_name": "Tomato___healthy", "md5": "hash1"},
            {"filepath": "b1.jpg", "class_name": "Tomato___healthy", "md5": "hash_conflict"},
            {"filepath": "c1.jpg", "class_name": "Tomato___Late_blight", "md5": "hash_conflict"},
            {"filepath": "d1.jpg", "class_name": "Tomato___Late_blight", "md5": "hash2"},
        ]
    )
    dedup_df, stats = deduplicate_records(df)

    assert stats["cross_class_collisions_removed"] == 2
    assert stats["within_class_duplicates_removed"] == 1
    assert len(dedup_df) == 2
    assert set(dedup_df["md5"]) == {"hash1", "hash2"}


def test_create_splits_is_deterministic_and_leakage_free(tmp_path: Path) -> None:
    """Splits have zero filepath/MD5 overlap and identical output across runs."""
    raw_dir = _create_split_test_dataset(tmp_path / "raw")
    splits_a = tmp_path / "splits_a"
    splits_b = tmp_path / "splits_b"

    summary_a = create_splits(raw_dir_override=raw_dir, splits_dir_override=splits_a)
    summary_b = create_splits(raw_dir_override=raw_dir, splits_dir_override=splits_b)

    assert summary_a["deduplication"]["within_class_duplicates_removed"] == 1
    assert summary_a["split_counts"] == summary_b["split_counts"]
    assert summary_a["md5_overlap_verified"] == 0

    train_a = pd.read_csv(splits_a / "train.csv")
    train_b = pd.read_csv(splits_b / "train.csv")
    val_a = pd.read_csv(splits_a / "val.csv")
    test_a = pd.read_csv(splits_a / "test.csv")

    assert train_a["filepath"].tolist() == train_b["filepath"].tolist()
    assert set(train_a["md5"]).isdisjoint(set(val_a["md5"]))
    assert set(train_a["md5"]).isdisjoint(set(test_a["md5"]))
    assert set(val_a["md5"]).isdisjoint(set(test_a["md5"]))

    mapping = json.loads((splits_a / "class_mapping.json").read_text(encoding="utf-8"))
    assert mapping["num_classes"] == 2


def test_preprocess_converts_bgr_to_rgb_and_normalizes(tmp_path: Path) -> None:
    """OpenCV preprocessor preserves RGB channel order and scales to [0, 1]."""
    red_path = tmp_path / "pure_red.png"
    Image.new("RGB", (128, 128), color=(255, 0, 0)).save(red_path, format="PNG")

    arr = preprocess_image_from_path(red_path, image_size=(224, 224), normalize=True)
    assert arr.shape == (224, 224, 3)
    assert arr.dtype == np.float32
    assert arr.min() >= 0.0 and arr.max() <= 1.0
    # Red channel (index 0) must be ~1.0 while green/blue are ~0.0
    assert float(arr[:, :, 0].mean()) > 0.99
    assert float(arr[:, :, 1].mean()) < 0.01
    assert float(arr[:, :, 2].mean()) < 0.01

    arr_bytes = preprocess_image_from_bytes(red_path.read_bytes(), image_size=(224, 224))
    assert np.allclose(arr, arr_bytes)


def test_build_tf_dataset_shapes_ranges_and_val_determinism(tmp_path: Path) -> None:
    """tf.data pipeline emits expected shapes/dtypes and deterministic val batches."""
    raw_dir = _create_split_test_dataset(tmp_path / "raw")
    splits_dir = tmp_path / "splits"
    create_splits(raw_dir_override=raw_dir, splits_dir_override=splits_dir)

    train_df = pd.read_csv(splits_dir / "train.csv")
    val_df = pd.read_csv(splits_dir / "val.csv")

    train_ds = build_tf_dataset(
        train_df,
        image_size=(224, 224),
        batch_size=4,
        is_training=True,
        seed=42,
    )
    val_ds = build_tf_dataset(
        val_df,
        image_size=(224, 224),
        batch_size=4,
        is_training=False,
        seed=42,
    )

    train_images, train_labels = next(iter(train_ds))
    assert train_images.shape[1:] == (224, 224, 3)
    assert train_images.dtype == tf.float32
    assert train_labels.dtype == tf.int32
    assert float(tf.reduce_min(train_images)) >= 0.0
    assert float(tf.reduce_max(train_images)) <= 1.0

    # Validation dataset must match direct OpenCV preprocessing identically
    val_images, val_labels = next(iter(val_ds))
    expected_first = preprocess_image_from_path(val_df.iloc[0]["filepath"], image_size=(224, 224))
    assert np.allclose(val_images[0].numpy(), expected_first, atol=1e-6)
    assert int(val_labels[0].numpy()) == int(val_df.iloc[0]["label_idx"])
