"""Sample leaf gallery management, image optimization, and cached loading."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "assets" / "samples"
MAX_SAMPLE_DIM = 800

_DEMO_SAMPLE_SPECS = [
    {
        "filename": "sample_healthy.jpg",
        "label": "Tomato___healthy",
        "title": "Healthy leaf",
        "caption": "Uniform green lamina, no lesions",
        "base_rgb": (54, 142, 60),
        "spots": [],
    },
    {
        "filename": "sample_early_blight.jpg",
        "label": "Tomato___Early_blight",
        "title": "Early blight",
        "caption": "Dark concentric ring spots",
        "base_rgb": (68, 138, 56),
        "spots": [(95, 110, 24, (92, 54, 28)), (155, 145, 18, (112, 68, 32))],
    },
    {
        "filename": "sample_late_blight.jpg",
        "label": "Tomato___Late_blight",
        "title": "Late blight",
        "caption": "Large water-soaked dark blotches",
        "base_rgb": (72, 128, 62),
        "spots": [(120, 125, 38, (58, 48, 38)), (85, 160, 26, (76, 66, 48))],
    },
    {
        "filename": "sample_septoria.jpg",
        "label": "Tomato___Septoria_leaf_spot",
        "title": "Septoria spot",
        "caption": "Many small dark-rimmed spots",
        "base_rgb": (62, 140, 58),
        "spots": [
            (90, 95, 8, (130, 112, 85)),
            (130, 105, 7, (128, 110, 82)),
            (110, 140, 8, (132, 114, 86)),
            (145, 150, 7, (126, 108, 80)),
        ],
    },
    {
        "filename": "sample_yellow_curl.jpg",
        "label": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "title": "Yellow leaf curl",
        "caption": "Marginal chlorosis & yellowing",
        "base_rgb": (176, 184, 54),
        "spots": [(112, 112, 32, (198, 198, 66))],
    },
]


def optimize_image_bytes(
    raw_bytes: bytes,
    *,
    max_dim: int = MAX_SAMPLE_DIM,
    quality: int = 85,
) -> bytes:
    """Resize an image to at most `max_dim` px and compress as RGB JPEG."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        rgb.save(out, format="JPEG", quality=quality, optimize=True)
        return out.getvalue()


def _render_procedural_leaf(spec: dict[str, Any], size: int = 256) -> bytes:
    """Create a clean, royalty-free synthetic leaf illustration for offline demo fallback."""
    img = Image.new("RGB", (size, size), color=(236, 242, 236))
    draw = ImageDraw.Draw(img)

    # Leaf blade silhouette
    draw.polygon(
        [(size // 2, 24), (204, 110), (176, 214), (size // 2, 230), (80, 214), (52, 110)],
        fill=spec["base_rgb"],
    )
    # Central midrib and lateral veins
    vein_color = (188, 216, 174)
    draw.line([(size // 2, 34), (size // 2, 236)], fill=vein_color, width=3)
    for y in (85, 130, 175):
        draw.line([(size // 2, y), (76, y - 18)], fill=vein_color, width=2)
        draw.line([(size // 2, y), (180, y - 18)], fill=vein_color, width=2)

    for cx, cy, r, color in spec["spots"]:
        draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill=color)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def ensure_sample_leaves(samples_dir: Path | None = None) -> Path:
    """Ensure `app/assets/samples/` contains demo leaf images and manifest metadata."""
    target_dir = samples_dir or SAMPLES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = target_dir / "manifest.json"

    if manifest_path.is_file() and any(target_dir.glob("*.jpg")):
        return target_dir

    entries = []
    for spec in _DEMO_SAMPLE_SPECS:
        img_bytes = _render_procedural_leaf(spec)
        (target_dir / spec["filename"]).write_bytes(img_bytes)
        entries.append(
            {
                "filename": spec["filename"],
                "label": spec["label"],
                "title": spec["title"],
                "caption": spec["caption"],
                "source": "Procedural demo illustration (CC0 / AgroVision generated)",
            }
        )
    manifest_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    return target_dir


def populate_samples_from_test_split(
    test_csv_path: str | Path,
    samples_dir: Path | None = None,
    *,
    max_samples: int = 5,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Copy diverse real tomato leaves from PlantVillage `test.csv` into `app/assets/samples/`."""
    test_csv = Path(test_csv_path)
    if not test_csv.is_file():
        raise FileNotFoundError(f"Test split CSV not found: {test_csv}")

    df = pd.read_csv(test_csv)
    target_dir = samples_dir or SAMPLES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    selected_rows = []
    for _, group in df.groupby("class_name"):
        selected_rows.append(group.sample(n=1, random_state=seed).iloc[0])
    chosen = pd.DataFrame(selected_rows).head(max_samples)

    manifest: list[dict[str, str]] = []
    for idx, row in enumerate(chosen.itertuples(index=False), start=1):
        src = Path(str(row.filepath))
        if not src.is_file():
            continue
        optimized = optimize_image_bytes(src.read_bytes(), max_dim=MAX_SAMPLE_DIM)
        out_name = f"pv_sample_{idx}_{row.class_name}.jpg"
        (target_dir / out_name).write_bytes(optimized)
        short_title = str(row.class_name).replace("Tomato___", "").replace("_", " ").title()
        manifest.append(
            {
                "filename": out_name,
                "label": str(row.class_name),
                "title": short_title,
                "caption": "PlantVillage test split",
                "source": "PlantVillage holdout test split",
            }
        )

    if manifest:
        (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


@st.cache_data(show_spinner=False)
def load_sample_catalog(samples_dir_str: str | None = None) -> list[dict[str, Any]]:
    """Load and cache optimized sample leaf thumbnails and raw bytes."""
    target_dir = ensure_sample_leaves(Path(samples_dir_str) if samples_dir_str else None)
    manifest_path = target_dir / "manifest.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))

    catalog: list[dict[str, Any]] = []
    for entry in entries:
        img_path = target_dir / entry["filename"]
        if not img_path.is_file():
            continue
        raw_bytes = img_path.read_bytes()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            thumb = ImageOps.fit(img.convert("RGB"), (220, 220), Image.Resampling.LANCZOS)
        catalog.append(
            {
                "filename": entry["filename"],
                "label": entry["label"],
                "title": entry["title"],
                "caption": entry["caption"],
                "source": entry.get("source", ""),
                "bytes": raw_bytes,
                "thumbnail": thumb,
            }
        )
    return catalog


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare AgroVision demo sample leaves.")
    parser.add_argument(
        "--from-test-split",
        default=None,
        help="Optional path to data/splits/test.csv to extract real PlantVillage examples.",
    )
    args = parser.parse_args()
    if args.from_test_split:
        items = populate_samples_from_test_split(args.from_test_split)
        print(f"Populated {len(items)} PlantVillage samples in {SAMPLES_DIR}")
    else:
        out_dir = ensure_sample_leaves()
        print(f"Demo samples ready in {out_dir}")
