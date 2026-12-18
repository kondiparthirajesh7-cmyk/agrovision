"""Pure filtering and cached thumbnail helpers for the History Gallery."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Sequence

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps


def filter_history_gallery(
    df: pd.DataFrame,
    *,
    diseases: Sequence[str] | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    wrong_only: bool = False,
    low_confidence_only: bool = False,
    confidence_threshold: float = 0.60,
) -> pd.DataFrame:
    """Filter prediction history for the thumbnail gallery.

    Args:
        df: Joined prediction + feedback DataFrame from `fetch_prediction_history`.
        diseases: Optional list of `predicted_class` values to retain.
        start_date: Inclusive UTC start date filter.
        end_date: Inclusive UTC end date filter.
        wrong_only: If True, retains only scans marked Wrong (`is_correct == 0`).
        low_confidence_only: If True, retains uncertain or sub-threshold scans.
        confidence_threshold: Threshold used for `low_confidence_only`.

    Returns:
        Filtered DataFrame preserving newest-first order.
    """
    if df.empty:
        return df.copy()

    mask = pd.Series(True, index=df.index)

    if diseases:
        mask &= df["predicted_class"].isin(list(diseases))

    if start_date is not None or end_date is not None:
        parsed_dates = pd.to_datetime(df["created_at"], utc=True, errors="coerce").dt.date
        if start_date is not None:
            mask &= parsed_dates >= start_date
        if end_date is not None:
            mask &= parsed_dates <= end_date

    if wrong_only:
        mask &= df["is_correct"] == 0

    if low_confidence_only:
        mask &= (df["is_uncertain"] == 1) | (df["confidence"] < float(confidence_threshold))

    return df.loc[mask].reset_index(drop=True)


@st.cache_data(show_spinner=False, max_entries=200)
def load_gallery_thumbnail(
    image_path_str: str,
    size: tuple[int, int] = (240, 240),
) -> Image.Image | None:
    """Load and center-crop a logged scan image for uniform gallery cards."""
    path = Path(image_path_str)
    if not path.is_file():
        return None
    try:
        with Image.open(path) as img:
            return ImageOps.fit(img.convert("RGB"), size, Image.Resampling.LANCZOS)
    except OSError:
        return None
