# AgroVision UI & UX Engineering Reference

This document summarizes the AgroVision Streamlit frontend architecture, design tokens, modular helpers, performance/accessibility choices, and viva defense notes. All UI components sit strictly on top of the untouched ML inference (`src/inference/`) and Hindsight Memory (`src/memory/`) layers.

---

## 1. Design System & Theming

- **Configuration:** [`.streamlit/config.toml`](../.streamlit/config.toml) configures dual light/dark palettes (`[theme.light]`, `[theme.dark]`, and `[theme.light.sidebar]` / `[theme.dark.sidebar]`), typography, and card styling without breaking user theme toggling.
- **Centralized Tokens:** [`app/ui/theme.py`](../app/ui/theme.py) defines `BRAND`, `TYPOGRAPHY`, `PALETTE_LIGHT`, `PALETTE_DARK`, `STATUS_META`, `get_active_palette()`, and `inject_custom_css()`.
- **Stylesheet:** [`app/ui/style.css`](../app/ui/style.css) loads Google Fonts (`Plus Jakarta Sans`, `Inter`, `JetBrains Mono`) and responsive `.agro-*` rules including `@media (max-width: 640px)` mobile stacking.
- **Semantic Status Tokens:** Never convey status by color alone — healthy (`green` + `:material/check_circle:`), warning/low-confidence (`orange` + `:material/warning:`), and diseased (`red` + `:material/error:`) always pair icon, badge label, and color.

---

## 2. Multipage Architecture & UI Modules

The entrypoint [`app/app.py`](../app/app.py) sets `st.set_page_config(...)`, initializes shared session state (`agro_threshold`, `agro_show_gradcam`, `agro_language`), renders persistent sidebar controls, and mounts top navigation via `st.navigation(..., position="top")`:

| Page / Module | Purpose |
|---|---|
| [`app/app_pages/diagnose.py`](../app/app_pages/diagnose.py) | Hero flow, `Upload file` / `Camera capture` / `Batch scan` switcher, 5 clickable sample leaves, blended Grad-CAM viewer, Plotly confidence gauge + Top-3 bars, HSV severity estimate, localized 4-tab advice, PDF & CSV downloads, and thumbs up/down feedback |
| [`app/app_pages/history.py`](../app/app_pages/history.py) | Filterable scan thumbnail gallery (disease, date range, wrong only, low confidence), `@st.dialog` scan inspection & review actions, pending approval queue, and tabular history/version logs |
| [`app/app_pages/insights.py`](../app/app_pages/insights.py) | Active model badge, KPI cards, **Hindsight model-learning progress** card (strictly from real SQLite DB rows), disease distribution donut chart, and daily/cumulative feedback accuracy trend |
| [`app/app_pages/about.py`](../app/app_pages/about.py) | Pipeline summary, PlantVillage lab-background limitations, hindsight safeguards, and agronomic disclaimer |
| [`app/ui/components.py`](../app/ui/components.py) | `hero_header()`, `HERO_LEAF_SVG`, `disease_badge()`, `result_card()`, `confidence_gauge()`, `top_k_bar_chart()`, `low_confidence_callout()`, `tip_card()`, `empty_state()`, `safety_disclaimer_banner()`, `footer()` |
| [`app/ui/resources.py`](../app/ui/resources.py) | `@st.cache_resource` loader for `.keras` checkpoint, class map, temperature scaler, and `treatments.json`, plus `blend_gradcam_overlay()` and artifact checks |
| [`app/ui/samples.py`](../app/ui/samples.py) | `optimize_image_bytes()`, offline demo leaf generator (`app/assets/samples/`), optional PlantVillage `test.csv` importer, and `@st.cache_data` sample catalog |
| [`app/ui/severity.py`](../app/ui/severity.py) | `estimate_leaf_severity()` OpenCV HSV chlorophyll vs. chlorosis/necrosis segmentation (`Mild` < 15%, `Moderate` 15–39.9%, `Severe` >= 40%), explicitly marked `is_estimate=True` |
| [`app/ui/i18n.py`](../app/ui/i18n.py) | Offline `English`, `Hindi`, and `Telugu` translation lookup backed by `src/knowledge/translations.json` |
| [`app/ui/pdf_report.py`](../app/ui/pdf_report.py) | `build_diagnosis_pdf()` A4 1-page report exporter (`fpdf2`) with Latin-1 safe core-font coercion (`_pdf_safe`) |
| [`app/ui/gallery.py`](../app/ui/gallery.py) | `filter_history_gallery()` and `@st.cache_data` `load_gallery_thumbnail()` |
| [`app/ui/insights_charts.py`](../app/ui/insights_charts.py) | `summarize_insights()`, `compute_learning_progress()`, `build_disease_donut_chart()`, `build_accuracy_trend_chart()` |
| [`app/ui/batch.py`](../app/ui/batch.py) | `summarize_batch_results()` weighted multi-leaf Field Health Score and sortable table builder |

*(Legacy entrypoint helper [`app/pages/1_History_and_Analytics.py`](../app/pages/1_History_and_Analytics.py) preserves `render_history_body()` for backwards compatibility with Phase 12 tests.)*

---

## 3. Performance, Accessibility & Safety Rules Followed

1. **Zero redundant model reruns:** The TensorFlow/Keras checkpoint loads once via `@st.cache_resource`; adjusting the Grad-CAM blend slider, threshold slider, or display language reads cached tensors from `st.session_state["cached_prediction"]`.
2. **Accessible media & charts:** Every `st.image`, `st.plotly_chart`, `st.line_chart`, and `st.dataframe` specifies descriptive `alt=` text; no deprecated `use_container_width` calls remain (`width="stretch"` / `width="content"` used throughout).
3. **Truthful database metrics:** `compute_learning_progress()` compares baseline `v1` vs. active model holdout `test_accuracy` strictly from `model_version` rows in SQLite and avoids inventing improvement figures when only one version is registered.
4. **Chemical safety disclaimer:** `BRAND["disclaimer"]` (`"AI-assisted suggestion; confirm with an agricultural expert before applying chemicals."`) renders prominently inside guidance cards, PDF exports, Batch scan summaries, Insights, About, and every footer.

---

## 4. UI/UX Viva Defense Notes

1. **Why separate `app/ui/` helpers from Streamlit page scripts?**
   Extracting pure functions (`estimate_leaf_severity`, `build_diagnosis_pdf`, `summarize_batch_results`, `compute_learning_progress`, `filter_history_gallery`) makes UI business logic unit-testable with `pytest` in milliseconds, without spawning TensorFlow or a browser.
2. **How do you keep slider interactions responsive on CPU laptops?**
   MobileNetV2 and `treatments.json` stay pinned in `@st.cache_resource`, while raw logits/confidence/heatmap arrays stay in `st.session_state`. Changing the Grad-CAM blend alpha, uncertainty threshold, or Hindi/Telugu language recomputes only lightweight NumPy/JSON overlays cleanly without rerunning inference.
3. **Why use offline JSON (`translations.json`) instead of a live translation API?**
   Farm diagnostics apps often run in low-connectivity or sandboxed environments; offline JSON guarantees zero network latency, deterministic agronomic terminology for chemical/organic instructions, and zero API costs.
4. **Why coerce PDF report text with `_pdf_safe`?**
   `fpdf2`'s built-in `Helvetica` core font only supports Latin-1 glyphs. Passing English advice + `_pdf_safe()` guarantees the PDF download button never raises encoding exceptions even when the user browses the web UI in Devanagari (Hindi) or Telugu script.
5. **Why is leaf severity labeled strictly as an estimate?**
   HSV color thresholding separates healthy chlorophyll green from yellowing/necrotic tissue quickly via OpenCV, but lighting shadows or background soil can shift segmentation boundaries. Labeling it as a visual estimate prevents false clinical precision.
6. **How did you ensure the UI works on mobile viewports and dark mode?**
   `.streamlit/config.toml` provides explicit light and dark palettes, `theme.py` reads `st.context.theme.type` dynamically for Plotly charts, and `st.grid(...)` / `st.columns(...)` plus `@media (max-width: 640px)` rules stack cards vertically on narrow screens.
7. **How does the UI safeguard Hindsight Memory data quality?**
   Thumbs-down corrections collect optional true labels and field notes into a `pending` reviewer queue on `History` rather than retraining blindly on potentially noisy or adversarial user clicks.
8. **What happens if no trained `.keras` checkpoint or history rows exist yet?**
   Every page has designed empty and error states: `Diagnose` displays actionable training commands + clickable sample gallery previews, while `History` and `Insights` render friendly empty states (`empty_state()`) without crashing.
