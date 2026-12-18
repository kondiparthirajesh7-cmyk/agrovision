"""Batch leaf scanning aggregation and overall field health score calculation."""

from __future__ import annotations

from typing import Any

import pandas as pd


def _leaf_health_points(row: dict[str, Any]) -> float:
    """Compute a normalized [0, 100] health contribution for one leaf scan."""
    if bool(row.get("is_uncertain", False)):
        return 50.0
    pred = str(row.get("predicted_class", "")).lower()
    if "healthy" in pred:
        return 100.0
    sev = str(row.get("severity_level", "Moderate"))
    if sev == "Mild":
        return 60.0
    if sev == "Severe":
        return 10.0
    return 35.0


def summarize_batch_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate multi-leaf batch predictions into a summary table and field health score.

    Args:
        records: List of dicts per scanned image containing `filename`, `predicted_class`,
            `display_label`, `confidence`, `severity_level`, `affected_pct`, `is_uncertain`,
            `latency_ms`, and optional `error`.

    Returns:
        Dictionary with `total_leaves`, `failed_count`, `healthy_count`, `diseased_count`,
        `uncertain_count`, `field_health_score`, `health_tier`, `badge_color`, and `table_df`.
    """
    valid = [r for r in records if not r.get("error")]
    failed_count = len(records) - len(valid)

    if not valid:
        empty_df = pd.DataFrame(
            columns=["Leaf file", "Diagnosis", "Confidence", "Severity (est.)", "Status", "Latency (ms)"]
        )
        return {
            "total_leaves": 0,
            "failed_count": failed_count,
            "healthy_count": 0,
            "diseased_count": 0,
            "uncertain_count": 0,
            "field_health_score": 0.0,
            "health_tier": "No valid scans",
            "badge_color": "gray",
            "table_df": empty_df,
        }

    healthy_count = 0
    diseased_count = 0
    uncertain_count = 0
    points_total = 0.0
    rows: list[dict[str, Any]] = []

    for rec in valid:
        is_uncertain = bool(rec.get("is_uncertain", False))
        pred_cls = str(rec.get("predicted_class", ""))
        is_healthy = (not is_uncertain) and ("healthy" in pred_cls.lower())

        if is_uncertain:
            uncertain_count += 1
            status = "Uncertain"
        elif is_healthy:
            healthy_count += 1
            status = "Healthy"
        else:
            diseased_count += 1
            status = "Diseased"

        points_total += _leaf_health_points(rec)

        sev_lvl = rec.get("severity_level") or "N/A"
        aff_pct = rec.get("affected_pct")
        sev_text = (
            f"{sev_lvl} ({float(aff_pct):.1f}%)"
            if aff_pct is not None and not is_uncertain
            else "N/A"
        )
        rows.append(
            {
                "Leaf file": str(rec.get("filename", "image")),
                "Diagnosis": str(rec.get("display_label", pred_cls)),
                "Confidence": f"{float(rec.get('confidence', 0.0)):.1%}",
                "Severity (est.)": sev_text,
                "Status": status,
                "Latency (ms)": round(float(rec.get("latency_ms", 0.0)), 1),
            }
        )

    score = round(min(100.0, max(0.0, points_total / len(valid))), 1)
    if score >= 80.0:
        tier = "Healthy"
        badge_color = "green"
    elif score >= 50.0:
        tier = "Watch"
        badge_color = "orange"
    else:
        tier = "At risk"
        badge_color = "red"

    return {
        "total_leaves": len(valid),
        "failed_count": failed_count,
        "healthy_count": healthy_count,
        "diseased_count": diseased_count,
        "uncertain_count": uncertain_count,
        "field_health_score": score,
        "health_tier": tier,
        "badge_color": badge_color,
        "table_df": pd.DataFrame(rows),
    }
