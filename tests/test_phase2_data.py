"""Unit and integration tests for Phase 2 data discovery, integrity scan, and EDA."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from src.data.eda import run_eda
from src.data.loader import discover_class_dirs, scan_dataset


def _create_synthetic_dataset(root: Path) -> Path:
    """Create a small nested dataset with tomato classes, non-tomato class, and corruption."""
    nested = root / "PlantVillage"
    healthy_dir = nested / "Tomato___healthy"
    blight_dir = nested / "Tomato___Early_blight"
    potato_dir = nested / "Potato___healthy"

    for d in (healthy_dir, blight_dir, potato_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Create valid RGB JPEGs with distinct pixel colors so MD5s differ
    for idx in range(3):
        img = Image.new("RGB", (256, 256), color=(10 * idx, 150, 20))
        img.save(healthy_dir / f"healthy_{idx}.jpg", format="JPEG")

    for idx in range(2):
        img = Image.new("RGB", (224, 224), color=(180, 40 * idx, 10))
        img.save(blight_dir / f"blight_{idx}.jpg", format="JPEG")

    # Non-tomato class that must be ignored
    Image.new("RGB", (256, 256), color=(100, 100, 100)).save(
        potato_dir / "potato_0.jpg", format="JPEG"
    )

    # Corrupted file inside a target class
    (blight_dir / "corrupted_bad.jpg").write_bytes(b"not-a-valid-jpeg-stream")

    return root


def test_discover_class_dirs_filters_tomato_only(tmp_path: Path) -> None:
    """Only folders matching target prefix are discovered, including nested layouts."""
    raw_dir = _create_synthetic_dataset(tmp_path)
    class_map = discover_class_dirs(raw_dir, class_prefix="Tomato")

    assert list(class_map.keys()) == ["Tomato___Early_blight", "Tomato___healthy"]
    assert len(class_map["Tomato___healthy"]) == 3
    assert len(class_map["Tomato___Early_blight"]) == 3


def test_discover_class_dirs_raises_when_missing(tmp_path: Path) -> None:
    """Missing raw directory raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        discover_class_dirs(tmp_path / "missing")


def test_scan_dataset_detects_corrupted_and_valid_metadata(tmp_path: Path) -> None:
    """Valid image dimensions/MD5 are recorded and corrupted files are isolated."""
    raw_dir = _create_synthetic_dataset(tmp_path)
    valid_df, corrupted_df = scan_dataset(raw_dir, class_prefix="Tomato")

    assert len(valid_df) == 5
    assert len(corrupted_df) == 1
    assert "corrupted_bad.jpg" in corrupted_df.iloc[0]["filepath"]
    assert set(valid_df["mode"]) == {"RGB"}
    assert set(valid_df["width"]) == {224, 256}


def test_run_eda_generates_all_report_artifacts(tmp_path: Path) -> None:
    """EDA pipeline writes JSON summary, corrupted CSV, and three PNG plots."""
    raw_dir = _create_synthetic_dataset(tmp_path / "raw")
    reports_dir = tmp_path / "reports"

    summary = run_eda(raw_dir_override=raw_dir, reports_dir_override=reports_dir)

    assert summary["num_classes"] == 2
    assert summary["total_valid_images"] == 5
    assert summary["total_corrupted_images"] == 1
    assert summary["imbalance_ratio_max_to_min"] == 1.5

    expected_files = [
        "eda_summary.json",
        "corrupted_files.csv",
        "class_distribution.png",
        "sample_grid.png",
        "image_size_stats.png",
    ]
    for filename in expected_files:
        artifact = reports_dir / filename
        assert artifact.is_file(), f"Missing EDA artifact: {artifact}"
        assert artifact.stat().st_size > 0

    loaded_json = json.loads((reports_dir / "eda_summary.json").read_text(encoding="utf-8"))
    assert loaded_json["class_counts"]["Tomato___healthy"] == 3
