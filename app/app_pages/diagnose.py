"""Diagnose page — upload/camera/samples, Grad-CAM blend, gauge, bars, and tabs."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path

import streamlit as st

from app.ui.batch import summarize_batch_results
from app.ui.components import (
    confidence_gauge,
    disease_badge,
    empty_state,
    footer,
    hero_header,
    low_confidence_callout,
    safety_disclaimer_banner,
    tip_card,
    top_k_bar_chart,
)
from app.ui.i18n import get_localized_advice, get_ui_text
from app.ui.pdf_report import build_diagnosis_pdf
from app.ui.resources import (
    blend_gradcam_overlay,
    check_artifacts_exist,
    format_class_label,
    get_cached_resources,
    run_prediction,
)
from app.ui.samples import load_sample_catalog
from app.ui.severity import estimate_leaf_severity
from src.inference.predictor import UNKNOWN_LABEL
from src.knowledge import lookup_treatment
from src.memory.db import (
    get_active_model_version,
    init_db,
    log_prediction,
    register_model_version,
    save_uploaded_image,
)
from src.memory.feedback import submit_feedback
from src.utils.config import load_config, resolve_path

cfg = load_config()
models_dir = resolve_path(cfg["paths"]["models_dir"])
splits_dir = resolve_path(cfg["paths"]["data_splits"])
treatments_path = resolve_path(cfg["paths"]["treatments_path"])
db_path = resolve_path(cfg["paths"]["db_path"])
uploads_dir = resolve_path(cfg["paths"]["uploads_dir"])
corrections_dir = resolve_path(cfg["paths"]["corrections_dir"])

init_db(db_path)

if "selected_sample" not in st.session_state:
    st.session_state.selected_sample = None
if "cached_prediction" not in st.session_state:
    st.session_state.cached_prediction = None

hero_header(
    "Tomato leaf disease diagnostics",
    "Upload a leaf photo, snap one with your camera, or try a sample leaf for calibrated AI diagnosis and Grad-CAM attention.",
    steps=[
        (":material/add_a_photo:", "1. Upload or snap", "Drag & drop a leaf photo, use your camera, or pick a sample."),
        (":material/biotech:", "2. Analyze", "Calibrated MobileNetV2 scoring + Grad-CAM attention."),
        (":material/healing:", "3. Act & learn", "Review treatment tips and submit feedback."),
    ],
)

active_version = get_active_model_version(db_path)
model_path = (
    Path(active_version["checkpoint_path"])
    if active_version and Path(active_version["checkpoint_path"]).is_file()
    else models_dir / "mobilenetv2_transfer.keras"
)
mapping_path = splits_dir / "class_mapping.json"
calibration_path = models_dir / "temperature_calibration.json"

threshold = float(st.session_state.get("agro_threshold", cfg["inference"]["confidence_threshold"]))
show_gradcam = bool(st.session_state.get("agro_show_gradcam", True))
selected_lang = str(st.session_state.get("agro_language", "English"))
ui_text = get_ui_text(selected_lang)

missing_msg = check_artifacts_exist(model_path, mapping_path)
resources_ready = False
if missing_msg is not None:
    st.error(
        f"{missing_msg}. Complete Stage A & Stage B (`split.py`, `train.py --model transfer`, `metrics.py`) first.",
        icon=":material/error:",
    )
else:
    try:
        model, idx_to_class, temperature, treatments = get_cached_resources(
            str(model_path.resolve()),
            str(mapping_path.resolve()),
            str(calibration_path.resolve()),
            str(treatments_path.resolve()),
        )
        resources_ready = True
    except FileNotFoundError as exc:
        st.error(
            f"Model or split artifact missing: `{exc}`. "
            "Complete Stage A & Stage B (`split.py`, `train.py --model transfer`, `metrics.py`) first.",
            icon=":material/error:",
        )

if resources_ready:
    if active_version is None:
        version_id = register_model_version(
            db_path,
            version_id="v1.0-mobilenetv2",
            model_name="mobilenetv2_transfer",
            checkpoint_path=model_path,
            temperature=temperature,
            set_active=True,
            notes="Initial Stage B transfer model",
        )
    else:
        version_id = active_version["version_id"]

    with st.sidebar:
        st.caption(
            f"Model: `{model_path.name}` · T=`{temperature:.3f}` · {len(idx_to_class)} classes"
        )

# --- Step 2 & Step 7: Upload + Camera + Batch Scan + Clickable Sample Leaves ---
with st.container(border=True):
    st.subheader("Provide leaf image(s)", icon=":material/upload_file:")
    input_mode = st.segmented_control(
        "Image input source",
        options=["Upload file", "Camera capture", "Batch scan"],
        default="Upload file",
        key="diagnose_input_mode",
    )

    uploaded_file = None
    camera_file = None
    batch_files: list = []
    if input_mode == "Camera capture":
        camera_file = st.camera_input(
            "Take a close-up photo of a single tomato leaf",
            key="diagnose_camera_input",
        )
    elif input_mode == "Batch scan":
        batch_files = (
            st.file_uploader(
                "Upload multiple tomato leaf photos for a field health summary (.jpg, .jpeg, .png)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                key="diagnose_batch_uploader",
            )
            or []
        )
    else:
        uploaded_file = st.file_uploader(
            "Drag and drop or browse a tomato leaf image (.jpg, .jpeg, .png)",
            type=["jpg", "jpeg", "png"],
            key="diagnose_file_uploader",
        )

    if input_mode != "Batch scan":
        st.markdown("**Try a sample leaf**")
        samples = load_sample_catalog()
        sample_grid = st.grid(5, gap="small")
        for item in samples:
            with sample_grid.cell():
                with st.container(border=True, height="stretch"):
                    st.image(
                        item["thumbnail"],
                        width="stretch",
                        alt=f"Sample tomato leaf: {item['title']} ({item['caption']})",
                    )
                    st.markdown(f"**{item['title']}**")
                    st.caption(item["caption"])
                    st.space("stretch")
                    if st.button(
                        "Use sample",
                        key=f"sample_btn_{item['filename']}",
                        width="stretch",
                    ):
                        st.session_state.selected_sample = {
                            "bytes": item["bytes"],
                            "name": item["filename"],
                            "title": item["title"],
                        }

if input_mode == "Batch scan":
    if not batch_files:
        empty_state(
            "No batch images uploaded yet",
            "Select 2 or more tomato leaf photos above to score field health and generate a batch summary table.",
            icon=":material/collections:",
            action_hint="Each leaf is screened against your uncertainty threshold and HSV severity estimator.",
        )
    elif not resources_ready:
        st.warning(
            f"{len(batch_files)} image(s) queued, but batch screening cannot run until a trained checkpoint exists at `{model_path}`.",
            icon=":material/info:",
        )
    else:
        batch_fingerprint = hashlib.sha256(
            b"".join(
                hashlib.sha256(f.getvalue()).digest() + f.name.encode("utf-8", errors="ignore")
                for f in batch_files
            )
        ).hexdigest()
        cached_batch = st.session_state.get("cached_batch")
        if (
            cached_batch is None
            or cached_batch.get("fingerprint") != batch_fingerprint
            or cached_batch.get("threshold") != threshold
        ):
            batch_records: list[dict] = []
            progress = st.progress(0, text="Running batch leaf screening...")
            for idx, bf in enumerate(batch_files):
                try:
                    pred = run_prediction(
                        bf.getvalue(),
                        filename=bf.name,
                        model=model,
                        idx_to_class=idx_to_class,
                        temperature=temperature,
                        threshold=threshold,
                        include_gradcam=False,
                    )
                    sev = estimate_leaf_severity(pred["preprocessed_image"])
                    is_unc = float(pred["confidence"]) < threshold
                    pred_cls = UNKNOWN_LABEL if is_unc else str(pred["raw_top_class"])
                    batch_records.append(
                        {
                            "filename": bf.name,
                            "predicted_class": pred_cls,
                            "display_label": format_class_label(pred_cls),
                            "confidence": float(pred["confidence"]),
                            "severity_level": sev["level"],
                            "affected_pct": sev["affected_pct"],
                            "is_uncertain": is_unc,
                            "latency_ms": float(pred["latency_ms"]),
                        }
                    )
                except Exception as exc:
                    batch_records.append({"filename": bf.name, "error": str(exc)})
                progress.progress(
                    (idx + 1) / len(batch_files),
                    text=f"Screened {idx + 1} of {len(batch_files)} leaves...",
                )
            progress.empty()
            st.session_state["cached_batch"] = {
                "fingerprint": batch_fingerprint,
                "threshold": threshold,
                "summary": summarize_batch_results(batch_records),
            }

        batch_summary = st.session_state["cached_batch"]["summary"]
        with st.container(border=True):
            st.subheader("Batch field health summary", icon=":material/agriculture:")
            st.badge(
                f"Field status: {batch_summary['health_tier']}",
                icon=":material/monitoring:",
                color=batch_summary["badge_color"],
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Field health score",
                f"{batch_summary['field_health_score']:.1f}%",
                border=True,
                height="stretch",
            )
            m2.metric("Leaves screened", batch_summary["total_leaves"], border=True, height="stretch")
            m3.metric("Healthy leaves", batch_summary["healthy_count"], border=True, height="stretch")
            m4.metric(
                "Diseased / Uncertain",
                f"{batch_summary['diseased_count']} / {batch_summary['uncertain_count']}",
                border=True,
                height="stretch",
            )

            if batch_summary["failed_count"] > 0:
                st.warning(
                    f"{batch_summary['failed_count']} file(s) could not be decoded as valid leaf images.",
                    icon=":material/warning:",
                )

            st.dataframe(
                batch_summary["table_df"],
                width="stretch",
                hide_index=True,
                alt="Batch leaf diagnosis summary table with predicted class, confidence, and estimated severity.",
            )
            st.download_button(
                "Download batch summary (CSV)",
                data=batch_summary["table_df"].to_csv(index=False).encode("utf-8"),
                file_name="agrovision_batch_summary.csv",
                mime="text/csv",
                icon=":material/download:",
            )
            safety_disclaimer_banner(ui_text.get("disclaimer"))

# Resolve active input bytes for single-leaf mode (upload/camera overrides sample).
raw_bytes: bytes | None = None
input_name: str | None = None

if input_mode != "Batch scan":
    if camera_file is not None:
        raw_bytes = camera_file.getvalue()
        input_name = f"camera_{uuid.uuid4().hex[:6]}.jpg"
        st.session_state.selected_sample = None
    elif uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        input_name = uploaded_file.name
        st.session_state.selected_sample = None
    elif st.session_state.selected_sample is not None:
        raw_bytes = st.session_state.selected_sample["bytes"]
        input_name = st.session_state.selected_sample["name"]
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(
                f"Active demo sample: **{st.session_state.selected_sample['title']}** (`{input_name}`)"
            )
            if st.button("Clear sample", key="clear_sample_btn"):
                st.session_state.selected_sample = None
                st.session_state.cached_prediction = None
                st.rerun()

if input_mode == "Batch scan":
    pass
elif raw_bytes is None:
    empty_state(
        "Ready for your first leaf scan",
        "Upload a file, take a camera photo, or click any sample leaf above to begin.",
        action_hint="Tip: Keep a single tomato leaf centered in even lighting for best results.",
    )
elif not resources_ready:
    st.warning(
        f"Image `{input_name}` is ready, but diagnosis cannot run until a trained checkpoint exists at `{model_path}`.",
        icon=":material/info:",
    )
else:
    upload_fingerprint = f"{hashlib.sha256(raw_bytes).hexdigest()}_{input_name}"
    cached = st.session_state.cached_prediction
    need_compute = (
        cached is None
        or cached.get("fingerprint") != upload_fingerprint
        or (show_gradcam and cached["result"].get("gradcam_heatmap") is None)
    )

    result = cached["result"] if cached and not need_compute else None
    if need_compute:
        try:
            with st.spinner("Analyzing leaf texture, color patterns, and Grad-CAM attention..."):
                result = run_prediction(
                    raw_bytes,
                    filename=input_name,
                    model=model,
                    idx_to_class=idx_to_class,
                    temperature=temperature,
                    threshold=threshold,
                    include_gradcam=show_gradcam,
                )
            st.session_state.cached_prediction = {
                "fingerprint": upload_fingerprint,
                "result": result,
            }
        except ValueError as exc:
            st.warning(f"Invalid image upload: {exc}", icon=":material/warning:")
            result = None
        except Exception as exc:  # pragma: no cover - defensive UI boundary
            st.error(f"Unexpected inference failure: {exc}", icon=":material/error:")
            result = None

    if result is not None:
        # Apply live threshold dynamically without re-running the neural network.
        is_uncertain = float(result["confidence"]) < threshold
        predicted_class = UNKNOWN_LABEL if is_uncertain else str(result["raw_top_class"])
        effective_result = {
            **result,
            "is_uncertain": is_uncertain,
            "predicted_class": predicted_class,
            "status": "unknown" if is_uncertain else "predicted",
            "confidence_threshold": threshold,
        }

        if st.session_state.get("last_logged_fingerprint") != upload_fingerprint:
            pid = uuid.uuid4().hex[:12]
            saved_path, sha256_hex = save_uploaded_image(
                raw_bytes,
                uploads_dir,
                filename=input_name,
                prediction_id=pid,
            )
            log_prediction(
                db_path,
                effective_result,
                image_path=saved_path,
                image_sha256=sha256_hex,
                model_version_id=version_id,
                prediction_id=pid,
            )
            st.session_state["last_logged_fingerprint"] = upload_fingerprint
            st.session_state["current_prediction_id"] = pid
            st.session_state["current_image_path"] = str(saved_path)

        # --- Step 3 & Step 6: Result Screen + Severity Estimate + Multi-Language + PDF Export ---
        severity_info = estimate_leaf_severity(effective_result["preprocessed_image"])
        english_advice = lookup_treatment(predicted_class, treatments)
        advice = get_localized_advice(predicted_class, selected_lang, english_advice)
        display_diagnosis = (
            advice["display_name"]
            if selected_lang != "English"
            else format_class_label(predicted_class)
        )

        col_left, col_right = st.columns([1.05, 1.0])
        blended_for_pdf = None

        with col_left:
            with st.container(border=True, height="stretch"):
                st.subheader("Visual inspection & Grad-CAM", icon=":material/center_focus_strong:")
                img_c1, img_c2 = st.columns(2)
                with img_c1:
                    st.image(
                        effective_result["preprocessed_image"],
                        width="stretch",
                        alt="Original tomato leaf resized to 224x224 RGB.",
                    )
                    st.caption("Original input")
                with img_c2:
                    if show_gradcam and effective_result.get("gradcam_heatmap") is not None:
                        blend_alpha = st.slider(
                            "Heatmap blend",
                            min_value=0.0,
                            max_value=0.85,
                            value=float(cfg["evaluation"]["gradcam_alpha"]),
                            step=0.05,
                            key="gradcam_blend_alpha",
                            help="Adjust Grad-CAM overlay intensity without re-running inference.",
                        )
                        blended_for_pdf = blend_gradcam_overlay(
                            effective_result["preprocessed_image"],
                            effective_result["gradcam_heatmap"],
                            alpha=blend_alpha,
                        )
                        st.image(
                            blended_for_pdf,
                            width="stretch",
                            alt="Grad-CAM attention overlay showing leaf regions driving prediction.",
                        )
                        st.caption("Grad-CAM attention overlay")
                    else:
                        st.info(
                            "Enable 'Show Grad-CAM heatmap' in the sidebar to inspect lesion focus.",
                            icon=":material/visibility_off:",
                        )

        with col_right:
            with st.container(border=True, height="stretch"):
                status_key = (
                    "warning"
                    if is_uncertain
                    else ("healthy" if "healthy" in predicted_class.lower() else "diseased")
                )
                disease_badge(status_key)
                st.subheader(display_diagnosis)
                st.caption(f"{ui_text['latency_label']}: {effective_result['latency_ms']:.1f} ms")

                if not is_uncertain:
                    sev_col1, sev_col2 = st.columns([1.2, 1])
                    sev_col1.metric(
                        ui_text["severity_label"],
                        f"{severity_info['level']} ({severity_info['affected_pct']:.1f}%)",
                        border=True,
                    )
                    with sev_col2:
                        st.badge(
                            f"Estimate: {severity_info['level']}",
                            icon=":material/straighten:",
                            color=severity_info["badge_color"],
                        )
                        st.caption(ui_text["severity_note"])

                confidence_gauge(
                    float(effective_result["confidence"]),
                    threshold=threshold,
                    title=ui_text["confidence_label"],
                )
                top_k_bar_chart(effective_result["top_k"], format_fn=format_class_label)

                pdf_bytes = build_diagnosis_pdf(
                    original_rgb=effective_result["preprocessed_image"],
                    gradcam_rgb=blended_for_pdf,
                    diagnosis=format_class_label(predicted_class),
                    confidence=float(effective_result["confidence"]),
                    severity_info=severity_info,
                    advice=english_advice,
                    scan_id=str(st.session_state.get("current_prediction_id") or "preview"),
                )
                st.download_button(
                    label=ui_text["download_pdf"],
                    data=pdf_bytes,
                    file_name=f"agrovision_report_{st.session_state.get('current_prediction_id', 'scan')}.pdf",
                    mime="application/pdf",
                    icon=":material/picture_as_pdf:",
                    width="stretch",
                )

        if is_uncertain:
            low_confidence_callout(
                float(effective_result["confidence"]),
                threshold,
                format_class_label(effective_result["raw_top_class"]),
            )

        # --- Guidance Tabs: About | Symptoms | Treatment (organic + chemical) | Prevention ---
        with st.container(border=True):
            st.subheader(
                f"{ui_text['guidance_heading']} — {advice['display_name']}",
                icon=":material/menu_book:",
            )
            st.caption(f"Pathogen: {advice['pathogen']} · Severity: {advice['severity']}")

            tab_about, tab_symptoms, tab_treatment, tab_prevention = st.tabs(
                [
                    f":material/info: {ui_text['tab_about']}",
                    f":material/symptoms: {ui_text['tab_symptoms']}",
                    f":material/medication: {ui_text['tab_treatment']}",
                    f":material/shield: {ui_text['tab_prevention']}",
                ]
            )
            with tab_about:
                st.write(advice.get("about", advice["display_name"]))
            with tab_symptoms:
                tip_card(ui_text["tab_symptoms"], advice["symptoms"], icon=":material/visibility:")
            with tab_treatment:
                org_items = advice.get("organic_treatment") or advice.get("treatment", [])
                chem_items = advice.get("chemical_treatment") or advice.get("treatment", [])
                t_col1, t_col2 = st.columns(2)
                with t_col1:
                    tip_card(ui_text["organic_heading"], org_items, icon=":material/eco:")
                with t_col2:
                    tip_card(ui_text["chemical_heading"], chem_items, icon=":material/science:")
            with tab_prevention:
                tip_card(ui_text["tab_prevention"], advice["prevention"], icon=":material/verified:")
            safety_disclaimer_banner(ui_text.get("disclaimer"))

        # --- Step 4: Friendly Thumbs Up/Down Feedback UX ---
        pid = st.session_state.get("current_prediction_id")
        if pid:
            with st.container(border=True):
                st.subheader("Was this correct?", icon=":material/thumbs_up_down:")
                st.caption("Your feedback trains AgroVision's hindsight memory on real field photos.")

                all_classes = sorted(idx_to_class.values())
                thumbs_key = f"fb_thumbs_{pid}"
                fb_sentiment = st.feedback("thumbs", key=thumbs_key)

                if fb_sentiment == 1:
                    if st.session_state.get(f"fb_thumbs_logged_{pid}") != "up":
                        fb_res = submit_feedback(
                            db_path,
                            prediction_id=pid,
                            is_correct=True,
                            true_label=effective_result["raw_top_class"],
                            corrections_dir=corrections_dir,
                            valid_classes=all_classes,
                            auto_approve=True,
                        )
                        st.session_state[f"fb_saved_{pid}"] = fb_res
                        st.session_state[f"fb_thumbs_logged_{pid}"] = "up"
                        st.toast(
                            "Thank you! Confirming accurate scans helps calibrate AgroVision.",
                            icon=":material/thumb_up:",
                        )
                    st.success(
                        "Marked as **Correct**. Thank you for verifying this prediction!",
                        icon=":material/check_circle:",
                    )

                elif fb_sentiment == 0:
                    default_idx = 0
                    if (
                        len(effective_result["top_k"]) > 1
                        and effective_result["top_k"][1]["class_name"] in all_classes
                    ):
                        default_idx = all_classes.index(effective_result["top_k"][1]["class_name"])

                    selected_true_label = st.selectbox(
                        "Search and select the true tomato leaf class",
                        options=all_classes,
                        index=default_idx,
                        format_func=format_class_label,
                        key=f"fb_label_{pid}",
                    )
                    fb_notes = st.text_input(
                        "Optional field notes",
                        placeholder="e.g., harsh sunlight, lower leaf lesions",
                        key=f"fb_notes_{pid}",
                    )
                    if st.button("Save correction", type="primary", key=f"fb_submit_{pid}"):
                        fb_res = submit_feedback(
                            db_path,
                            prediction_id=pid,
                            is_correct=False,
                            true_label=selected_true_label,
                            corrections_dir=corrections_dir,
                            valid_classes=all_classes,
                            auto_approve=bool(
                                cfg.get("memory", {}).get("auto_approve_feedback", False)
                            ),
                            notes=fb_notes or None,
                        )
                        st.session_state[f"fb_saved_{pid}"] = fb_res
                        st.session_state[f"fb_thumbs_logged_{pid}"] = "down"
                        st.toast(
                            "Thank you! This correction helps the model learn on future scans.",
                            icon=":material/school:",
                        )

                    saved_fb = st.session_state.get(f"fb_saved_{pid}")
                    if saved_fb and not saved_fb["is_correct"]:
                        st.success(
                            f"Correction saved as **{format_class_label(saved_fb['true_label'])}** "
                            f"(review status: `{saved_fb['reviewer_status']}`) to `{saved_fb['correction_image_path']}`.",
                            icon=":material/check_circle:",
                        )

footer()
