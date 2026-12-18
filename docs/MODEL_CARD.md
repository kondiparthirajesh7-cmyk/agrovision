# AgroVision Model Card

## 1. Model Details
- **Model Name:** AgroVision Tomato Leaf Disease Classifier (`mobilenetv2_transfer` / `mobilenetv2_hindsight`)
- **Architecture:** MobileNetV2 ImageNet backbone (`include_top=False`) + internal `Rescaling(2.0, offset=-1.0)` + `GlobalAveragePooling2D` + `Dropout(0.30)` + `Dense(128, relu)` + `Dropout(0.15)` + `Dense(10, softmax)`
- **Input Specification:** `224 x 224 x 3` RGB `float32` normalized to `[0.0, 1.0]` via shared OpenCV preprocessing (`src/data/preprocess.py`)
- **Calibration:** Post-hoc scalar Temperature Scaling (`src/evaluation/calibration.py`) fit strictly on `val.csv`
- **Decision Policy:** Calibrated top-1 probability `< 0.60` abstains as `"Unknown / Low Confidence"` (`src/inference/predictor.py`)
- **Explainability:** Spatial Grad-CAM heatmaps (`src/evaluation/gradcam.py`) over MobileNetV2's final spatial feature map

## 2. Intended Use & Scope
- **Primary Use:** Educational/research decision-support tool for identifying **10 PlantVillage tomato leaf classes** (9 diseases/pests + healthy) from single-leaf photos.
- **Out-of-Scope Uses:** Not certified for autonomous pesticide spraying, non-tomato crops, multi-leaf canopy wide shots, or replacing professional agronomic lab diagnostics.

## 3. Training & Evaluation Data
- **Dataset:** PlantVillage (filtered strictly to `Tomato*` classes via `src/data/loader.py`).
- **Leakage Controls:** Corrupted files isolated via two-pass PIL `verify()` + `load()`; exact duplicates and cross-class MD5 collisions removed before deterministic `70% / 15% / 15%` stratified splitting (`src/data/split.py`).
- **Imbalance Handling:** Balanced class weights computed strictly on `train.csv` (`src/models/transfer_model.py`).
- **Metrics:** Evaluated on untouched holdout `test.csv` using Accuracy, Macro-F1, Weighted-F1, Confusion Matrix, and Expected Calibration Error (ECE).

## 4. Known Limitations & Implemented Mitigations

### Limitation 1: Lab-Background Domain Shift (Field Accuracy Drop)
- **Risk:** PlantVillage images were captured in controlled laboratory lighting against uniform grey/neutral backgrounds. In real farm fields (harsh sunlight, shadows, soil/hand clutter, varied camera angles), classification accuracy drops and models can exploit background shortcuts ("Clever Hans" effect).
- **Implemented Mitigations:**
  1. **Photometric & Geometric Augmentation (`src/data/preprocess.py`):** Training-only random horizontal/vertical flips, rotation, zoom, contrast, and brightness jitter reduce lighting sensitivity.
  2. **Uncertainty Abstention + Temperature Calibration (`src/evaluation/calibration.py`, `src/inference/predictor.py`):** Prevents overconfident wrong diagnoses on out-of-distribution field photos by returning `"Unknown / Low Confidence"` below threshold `0.60`.
  3. **Grad-CAM Inspection (`src/evaluation/gradcam.py`):** Exposes when attention falls on background instead of leaf lesions.
  4. **Hindsight Memory Loop (`src/memory/retrain.py`):** Captures real field misclassifications, mixes approved corrections with stratified `train.csv` experience replay, and adapts the model to field imagery over time without catastrophic forgetting.

### Limitation 2: Wrong or Malicious User Feedback (Data Poisoning)
- **Risk:** In an open-feedback system, users can accidentally misidentify visually similar blights (`Early_blight` vs `Septoria_leaf_spot`) or intentionally submit poisoned labels (`healthy` labeled as `Late_blight`). Retraining blindly on raw feedback degrades model accuracy.
- **Implemented Safeguards:**
  1. **Mandatory Review Queue (`src/memory/feedback.py`, `app/pages/1_History_and_Analytics.py`):** Wrong-prediction corrections default to `reviewer_status = 'pending'` (`auto_approve_feedback: false`) and are excluded from retraining until explicitly approved by a reviewer.
  2. **Minimum Batch Threshold (`memory.min_approved_corrections: 5`):** Prevents single noisy samples from triggering erratic weight updates.
  3. **Strict Label Allowlist & Path Sanitization:** Only valid known classes from `class_mapping.json` are accepted.
  4. **Fixed Holdout Non-Regression Gate (`src/memory/retrain.py`):** Candidate models are promoted in `model_version` **only if** holdout `test.csv` `macro_f1` improves (or ties with lower loss). Regressing candidates are rejected automatically.

## 5. Agronomic Safety Disclaimer
Treatment recommendations in `src/knowledge/treatments.json` are general educational guidance. Always confirm viral/bacterial/fungal diagnoses with a local agricultural extension officer and follow local pesticide regulations before application.
