# AgroVision Live Demo Script (5-Minute Walkthrough)

## Pre-Demo Checklist
- Virtual environment activated (`.\venv\Scripts\Activate.ps1`)
- `models/mobilenetv2_transfer.keras`, `models/temperature_calibration.json`, and `data/splits/class_mapping.json` present
- 2–3 sample images ready from `data/splits/test.csv` (plus 1 blurry/non-leaf image to demonstrate abstention)

## Step-by-Step Walkthrough

### 1. Reproducible Pipeline & Metrics (~1 min)
- Show `configs/config.yaml` ("zero hardcoded paths or hyperparameters").
- Show `reports/model_comparison.md` and `reports/confusion_matrix.png` ("Baseline 3-block CNN vs MobileNetV2 transfer learning evaluated on leakage-free MD5-deduplicated holdout splits").
- Show `reports/calibration_reliability.png` ("Temperature scaling reduced ECE without altering accuracy").

### 2. Live Diagnosis & Grad-CAM (~1.5 min)
- Launch `streamlit run app/app.py`.
- Upload a diseased tomato leaf image from `data/splits/test.csv`.
- Point out:
  1. Instant cached prediction (`@st.cache_resource` + single `predict()` function).
  2. Calibrated confidence + Top-3 breakdown.
  3. Grad-CAM heatmap highlighting leaf lesions rather than background.
  4. Actionable symptoms, treatment, and prevention pulled from `src/knowledge/treatments.json`.

### 3. Uncertainty Thresholding (~30 sec)
- Upload a noisy/non-leaf image (or raise the sidebar threshold slider above top-1 confidence).
- Show that AgroVision cleanly abstains with **"Unknown / Low Confidence"** instead of misleading the farmer.

### 4. Hindsight Memory Loop (~2 min)
- On the main page, submit **Wrong** feedback with a corrected label -> show confirmation message and inspect `corrections/<true_label>/`.
- Open **History and Analytics** (`app/pages/1_History_and_Analytics.py`):
  - Show live KPIs, Accuracy-Over-Time chart (real feedback), filters, and the **Review Queue**.
  - Click **Approve** on the pending correction (explaining the anti-poisoning safeguard).
- In terminal, run `python -m src.memory.retrain --force --epochs 1`:
  - Point out experience replay mixing (`train.csv` + approved corrections), version registration, and the holdout `test.csv` promotion gate.
