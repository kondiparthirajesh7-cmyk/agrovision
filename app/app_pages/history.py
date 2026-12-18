"""History page — thumbnail scan gallery, filters, click-to-expand dialog, and review queue."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from app.ui.components import disease_badge, empty_state, footer, hero_header
from app.ui.gallery import filter_history_gallery, load_gallery_thumbnail
from app.ui.resources import format_class_label
from src.memory.analytics import (
    compute_accuracy_over_time,
    compute_feedback_metrics,
    fetch_model_versions,
)
from src.memory.db import fetch_prediction_history, init_db
from src.memory.feedback import update_reviewer_status
from src.utils.config import load_config, resolve_path

cfg = load_config()
db_path = resolve_path(cfg["paths"]["db_path"])
init_db(db_path)

threshold = float(st.session_state.get("agro_threshold", cfg["inference"]["confidence_threshold"]))


@st.dialog("Scan details", width="large")
def show_scan_detail_dialog(row_data: dict[str, Any]) -> None:
    """Display full scan image, prediction metadata, and review actions inside a modal."""
    pid = str(row_data["prediction_id"])
    img_col, meta_col = st.columns([1, 1.2])

    with img_col:
        img_path = Path(str(row_data.get("image_path", "")))
        if img_path.is_file():
            st.image(
                str(img_path),
                width="stretch",
                alt=f"Full saved leaf image for scan {pid}.",
            )
        else:
            st.info("Image file is no longer present on disk.", icon=":material/image_not_supported:")

    with meta_col:
        pred_cls = str(row_data["predicted_class"])
        is_uncertain = bool(row_data.get("is_uncertain"))
        status_key = "warning" if is_uncertain else ("healthy" if "healthy" in pred_cls.lower() else "diseased")
        disease_badge(status_key)
        st.subheader(format_class_label(pred_cls))
        st.caption(f"Scan ID `{pid}` · Model `{row_data.get('model_version_id') or 'N/A'}`")
        st.markdown(f"- **Calibrated confidence:** {float(row_data['confidence']):.1%}")
        st.markdown(f"- **Raw top class:** {format_class_label(str(row_data['raw_top_class']))}")
        st.markdown(f"- **Logged at (UTC):** `{row_data['created_at']}`")

        is_corr = row_data.get("is_correct")
        if pd.isna(is_corr):
            st.info("No user feedback submitted yet.", icon=":material/help:")
        elif int(is_corr) == 1:
            st.success("User confirmed this prediction was Correct.", icon=":material/thumb_up:")
        else:
            true_lbl = format_class_label(str(row_data.get("true_label", "")))
            rev_status = str(row_data.get("reviewer_status", "pending"))
            st.warning(
                f"Marked **Wrong** · True class: **{true_lbl}** · Review: `{rev_status}`",
                icon=":material/thumb_down:",
            )
            if rev_status == "pending":
                b1, b2 = st.columns(2)
                if b1.button("Approve correction", key=f"dlg_app_{pid}", type="primary", width="stretch"):
                    update_reviewer_status(db_path, pid, "approved")
                    st.rerun()
                if b2.button("Reject", key=f"dlg_rej_{pid}", width="stretch"):
                    update_reviewer_status(db_path, pid, "rejected")
                    st.rerun()


hero_header(
    "Scan history & review gallery",
    "Browse past leaf scans as a visual thumbnail gallery, filter edge cases, and review corrections for hindsight retraining.",
    eyebrow="Hindsight Memory",
)

history_df = fetch_prediction_history(db_path, limit=1000)
versions_df = fetch_model_versions(db_path)
kpis = compute_feedback_metrics(history_df)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total scans", kpis["total_predictions"], border=True)
k2.metric("Feedback received", kpis["feedback_count"], border=True)
k3.metric(
    "Live feedback accuracy",
    f"{kpis['observed_accuracy']:.1%}" if kpis["observed_accuracy"] is not None else "N/A",
    border=True,
)
k4.metric(
    "Corrections (approved / pending)",
    f"{kpis['approved_corrections']} / {kpis['pending_corrections']}",
    border=True,
)

if history_df.empty:
    empty_state(
        "No scans logged yet",
        "Run your first diagnosis on the Diagnose page to start building your scan history and review gallery.",
        icon=":material/photo_library:",
        action_hint="Tip: Try one of the sample leaves on the Diagnose page.",
    )
else:
    with st.container(border=True):
        st.markdown("**Filter scans**")
        f1, f2, f3, f4 = st.columns([1.4, 1.4, 0.9, 1.0], vertical_alignment="bottom")
        with f1:
            unique_classes = sorted(history_df["predicted_class"].dropna().unique().tolist())
            selected_diseases = st.multiselect(
                "Disease / class",
                options=unique_classes,
                format_func=format_class_label,
                key="gallery_disease_filter",
            )
        with f2:
            parsed_dates = pd.to_datetime(history_df["created_at"], utc=True, errors="coerce").dt.date.dropna()
            min_d = parsed_dates.min() if not parsed_dates.empty else None
            max_d = parsed_dates.max() if not parsed_dates.empty else None
            date_val = st.date_input(
                "Date range (UTC)",
                value=(min_d, max_d) if (min_d and max_d) else (),
                key="gallery_date_range",
            )
        with f3:
            wrong_only = st.toggle("Wrong only", value=False, key="gallery_wrong_only")
        with f4:
            low_conf_only = st.toggle("Low confidence", value=False, key="gallery_low_conf_only")

    start_d = date_val[0] if isinstance(date_val, tuple) and len(date_val) >= 1 else None
    end_d = date_val[1] if isinstance(date_val, tuple) and len(date_val) >= 2 else start_d

    filtered_df = filter_history_gallery(
        history_df,
        diseases=selected_diseases or None,
        start_date=start_d,
        end_date=end_d,
        wrong_only=wrong_only,
        low_confidence_only=low_conf_only,
        confidence_threshold=threshold,
    )

    tab_gallery, tab_review, tab_table = st.tabs(
        [
            f":material/grid_view: Thumbnail gallery ({len(filtered_df)})",
            f":material/fact_check: Review queue ({kpis['pending_corrections']})",
            ":material/table_chart: Logs, trend & versions",
        ]
    )

    with tab_gallery:
        if filtered_df.empty:
            empty_state(
                "No scans match your filters",
                "Try clearing the disease, date, or 'Wrong only' / 'Low confidence' toggles.",
                icon=":material/filter_alt_off:",
            )
        else:
            max_cards = 24
            shown = filtered_df.head(max_cards)
            if len(filtered_df) > max_cards:
                st.caption(f"Showing the latest {max_cards} of {len(filtered_df)} matching scans.")

            gallery_grid = st.grid(4, gap="medium")
            for _, row in shown.iterrows():
                pid = str(row["prediction_id"])
                pred_cls = str(row["predicted_class"])
                is_uncertain = bool(row["is_uncertain"])
                status_key = (
                    "warning"
                    if is_uncertain
                    else ("healthy" if "healthy" in pred_cls.lower() else "diseased")
                )

                with gallery_grid.cell():
                    with st.container(border=True, height="stretch"):
                        thumb = load_gallery_thumbnail(str(row["image_path"]))
                        if thumb is not None:
                            st.image(
                                thumb,
                                width="stretch",
                                alt=f"Scan {pid}: {format_class_label(pred_cls)}",
                            )
                        else:
                            st.caption(":material/image_not_supported: Image missing")

                        disease_badge(status_key)
                        st.markdown(f"**{format_class_label(pred_cls)}**")
                        st.caption(
                            f"{float(row['confidence']):.1%} · {str(row['created_at'])[:10]}"
                        )
                        if pd.notna(row.get("is_correct")) and int(row["is_correct"]) == 0:
                            st.caption(
                                f":orange[Marked wrong -> {format_class_label(str(row['true_label']))}]"
                            )
                        st.space("stretch")
                        if st.button("Inspect", key=f"gallery_inspect_{pid}", width="stretch"):
                            show_scan_detail_dialog(row.to_dict())

    with tab_review:
        pending_df = history_df[
            (history_df["is_correct"] == 0) & (history_df["reviewer_status"] == "pending")
        ]
        if pending_df.empty:
            st.success("No pending corrections awaiting review.", icon=":material/check_circle:")
        else:
            for _, row in pending_df.head(15).iterrows():
                pid = str(row["prediction_id"])
                with st.container(border=True):
                    c_img, c_meta, c_act = st.columns([0.9, 2.5, 1.2], vertical_alignment="center")
                    with c_img:
                        thumb = load_gallery_thumbnail(str(row["image_path"]), size=(140, 140))
                        if thumb is not None:
                            st.image(thumb, width=110, alt=f"Pending correction {pid}")
                    with c_meta:
                        st.markdown(f"**Scan `{pid}`** · Model `{row['model_version_id']}`")
                        st.markdown(
                            f"Predicted **{format_class_label(str(row['raw_top_class']))}** "
                            f"({float(row['confidence']):.1%}) → "
                            f"User label: **{format_class_label(str(row['true_label']))}**"
                        )
                    with c_act:
                        if st.button("Approve", key=f"rev_app_{pid}", type="primary", width="stretch"):
                            update_reviewer_status(db_path, pid, "approved")
                            st.rerun()
                        if st.button("Reject", key=f"rev_rej_{pid}", width="stretch"):
                            update_reviewer_status(db_path, pid, "rejected")
                            st.rerun()

    with tab_table:
        display_cols = [
            "prediction_id",
            "created_at",
            "model_version_id",
            "predicted_class",
            "confidence",
            "is_correct",
            "true_label",
            "reviewer_status",
            "latency_ms",
        ]
        st.dataframe(
            filtered_df[[c for c in display_cols if c in filtered_df.columns]],
            width="stretch",
            hide_index=True,
            alt="Filtered scan history log table",
        )
        trend_df = compute_accuracy_over_time(history_df, mode="daily")
        if not trend_df.empty:
            st.subheader("Daily feedback accuracy")
            st.line_chart(
                trend_df.set_index("period")[["accuracy"]],
                alt="Observed daily feedback accuracy over time",
            )
        if not versions_df.empty:
            st.subheader("Registered model versions")
            st.dataframe(
                versions_df,
                width="stretch",
                hide_index=True,
                alt="Registered model versions and metrics",
            )

footer()
