# AgroVision — Plant Disease Detection with Hindsight Memory

Production-style tomato leaf disease detection system combining **MobileNetV2 transfer learning**, **Temperature Scaling calibration**, **Grad-CAM visual explainability**, and a **human-reviewed Hindsight Memory retraining loop**.

## System Architecture

```mermaid
flowchart LR
    A[PlantVillage Raw Images] --> B[EDA & Integrity Scan<br/>src/data/eda.py]
    B --> C[MD5 Deduplication &<br/>Stratified Split<br/>src/data/split.py]
    C --> D[OpenCV + tf.data Pipeline<br/>src/data/preprocess.py]
    D --> E[Baseline CNN &<br/>MobileNetV2 Transfer<br/>src/training/train.py]
    E --> F[Val Temperature Scaling &<br/>Holdout Evaluation<br/>src/evaluation/metrics.py]
    F --> G[Single predict&#40;&#41; Service<br/>src/inference/predictor.py]
    G --> H[Streamlit UI + Grad-CAM +<br/>treatments.json<br/>app/app.py]
    H --> I[(SQLite Hindsight DB +<br/>data/uploads/)]
    I --> J[User Feedback &<br/>corrections/ Queue<br/>src/memory/feedback.py]
    J --> K[Reviewer Approval Gate<br/>app/app_pages/history.py]
    K --> L[Replay Fine-Tuning &<br/>Holdout Promotion Gate<br/>src/memory/retrain.py]
    L -->|Promoted if non-regressing| G
```

## Quickstart

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Place PlantVillage Tomato classes under data/raw/
python -m src.data.eda
python -m src.data.split

# 2. Train & compare models
python -m src.training.train --model baseline
python -m src.training.train --model transfer
python -m src.training.tracker
python -m src.evaluation.metrics

# 3. Launch Streamlit application
streamlit run app/app.py
```

## Results Table

Run `python -m src.training.tracker` and `python -m src.evaluation.metrics` on your split to populate exact metrics from `reports/model_comparison.md` and `reports/evaluation_summary.json`:

| Model | Params | Test Accuracy | Test Macro-F1 | ECE (Before -> After) | Avg Latency (ms/img) |
|---|---:|---:|---:|---:|---:|
| `baseline_cnn` (3 conv blocks) | `<run tracker>` | `<run tracker>` | `<run tracker>` | N/A | `<run tracker>` |
| `mobilenetv2_transfer` (2-stage + class weights) | `<run tracker>` | `<run tracker>` | `<run tracker>` | `<run metrics.py>` | `<run tracker>` |

## Documentation

- [UI Architecture & Viva Notes](docs/UI.md)
- [UI Assets & Licences](docs/ASSETS.md)
- [Screenshot Capture Checklist](docs/screenshots/README.md)
- [Model Card & Limitations](docs/MODEL_CARD.md)
- [Live Demo Script](docs/DEMO_SCRIPT.md)
- [15 Likely Viva Questions & Answers](docs/VIVA_QA.md)
- [1-Page Project Summary](docs/PROJECT_SUMMARY.md)

## UI Highlights & Screenshots Guide

AgroVision provides a dual-theme (Light & Dark), mobile-responsive Streamlit experience built across four navigation pages (`Diagnose`, `History`, `Insights`, `About`):

- **Diagnose (`app/app_pages/diagnose.py`):** File upload, camera capture, **Batch scan** (with Field Health Score & CSV export), 5 clickable demo leaf samples, interactive Grad-CAM blend slider, Plotly confidence gauge + Top-3 bars, OpenCV HSV severity estimate, English/Hindi/Telugu localization (`src/knowledge/translations.json`), downloadable A4 PDF diagnosis report, and thumbs up/down feedback.
- **History (`app/app_pages/history.py`):** Filterable thumbnail scan gallery, `@st.dialog` inspection modal, pending correction review queue, and tabular version logs.
- **Insights (`app/app_pages/insights.py`):** Total scan KPIs, DB-backed **Hindsight model-learning progress** card (`pending` / `approved` counts and real holdout delta since `v1`), disease distribution donut, and accuracy-over-time curve.

After training your checkpoint and running `.\venv\Scripts\streamlit.exe run app/app.py`, follow [docs/screenshots/README.md](docs/screenshots/README.md) to populate `docs/screenshots/*.png`:

| Screen | Capture Target | Suggested Path |
|---|---|---|
| Diagnose (Light) | Leaf + Grad-CAM + gauge + guidance tabs | `docs/screenshots/diagnose_light.png` |
| Diagnose (Dark / i18n) | Dark mode + Hindi/Telugu toggle + PDF report | `docs/screenshots/diagnose_dark.png` |
| Batch Scan | Multi-leaf summary table + Field Health Score | `docs/screenshots/batch_health.png` |
| History Gallery | Filter bar + thumbnail grid + detail dialog | `docs/screenshots/history_gallery.png` |
| Insights Dashboard | Learning progress card + donut + accuracy trend | `docs/screenshots/insights_dashboard.png` |

## Quality & CI

```powershell
ruff check .
pytest --cov=src.data --cov=src.inference --cov=src.memory --cov-report=term-missing
```
