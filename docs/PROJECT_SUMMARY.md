# AgroVision — 1-Page Project Summary

## Problem Statement
Tomato crops suffer heavy yield losses from fungal, bacterial, viral, and pest-induced foliar diseases whose early symptoms (e.g., *Early blight* vs *Target spot* vs *Septoria leaf spot*) are visually subtle. Standard deep-learning prototypes often suffer from **data leakage**, **uncalibrated overconfidence**, **black-box predictions**, and **static weights** that cannot adapt when field lighting differs from laboratory training sets.

## Solution Overview
**AgroVision** is an end-to-end, production-structured plant disease diagnosis platform for **10 PlantVillage Tomato classes** built with Python, TensorFlow/Keras, OpenCV, Streamlit, SQLite, and scikit-learn.

### Key Engineering Pillars
1. **Leakage-Free Data Engineering (`src/data/`):** Automated two-pass PIL integrity scanning, MD5 exact-duplicate/cross-class collision removal, deterministic stratified `70/15/15` splitting, and a shared OpenCV preprocessing + `tf.data` augmentation pipeline eliminating train/serve skew.
2. **Transfer Learning & Experiment Tracking (`src/models/`, `src/training/`):** Compares a lightweight 3-block Baseline CNN (~111K params) against two-stage fine-tuned **MobileNetV2** trained with `train.csv`-only balanced class weights, `EarlyStopping`, `ReduceLROnPlateau`, and `ModelCheckpoint`, tracked with Git commit SHAs in `reports/experiments.csv`.
3. **Calibration & Explainability (`src/evaluation/`):** Applies validation-fit **Temperature Scaling** to lower Expected Calibration Error (ECE), enables `"Unknown / Low Confidence"` abstention below `0.60`, and generates **Grad-CAM** lesion heatmaps alongside structured treatment advice (`src/knowledge/treatments.json`).
4. **Hindsight Memory Continuous Learning (`src/memory/`):** Logs every prediction and uploaded image to SQLite (`predictions`, `feedback`, `model_version`), routes user corrections into `corrections/<true_label>/` under a `pending` reviewer safeguard, and runs experience-replay fine-tuning (`retrain.py`) gated by non-regression on the fixed `test.csv` holdout.
5. **Production Readiness (`tests/`, `Dockerfile`, `Makefile`, `.github/workflows/ci.yml`):** Automated pytest coverage across data, inference, and SQLite, Ruff linting, pre-commit large-file/lint hooks, and containerized Streamlit deployment.
