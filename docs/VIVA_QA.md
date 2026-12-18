# AgroVision — 15 Likely Viva Questions & Strong Answers

### 1. Why did you filter PlantVillage to Tomato classes and how did you prevent data leakage?
We filtered strictly to the 10 Tomato classes via `discover_class_dirs`, computed MD5 hashes for every valid image, removed exact within-class duplicates and cross-class hash collisions *before* splitting, and asserted zero `filepath` and `md5` overlap across the `70% / 15% / 15%` stratified `train/val/test` CSVs (`src/data/split.py`).

### 2. Why build a 3-block Baseline CNN before using MobileNetV2?
In engineering, you establish a simple, interpretable performance floor first. Our ~111K-parameter `GlobalAveragePooling2D` CNN (`src/models/baseline_cnn.py`) verifies the `tf.data` pipeline, establishes training speed and baseline Macro-F1, and quantifies the exact accuracy gain from ImageNet transfer learning (`reports/model_comparison.md`).

### 3. Why use `GlobalAveragePooling2D` instead of `Flatten()`?
On `28x28x128` feature maps, `Flatten()` creates over 100K features feeding into Dense layers—causing millions of parameters, severe overfitting, and slow laptop CPU training. `GlobalAveragePooling2D` reduces spatial channels to 128 numbers, cutting parameters drastically and pairing cleanly with Grad-CAM.

### 4. How did you avoid train/serve skew between training and the Streamlit app?
Both `tf.data` training (`tf.numpy_function`) and live Streamlit inference (`predict()`) call the exact same OpenCV preprocessor (`preprocess_image_from_bytes` in `src/data/preprocess.py`: `BGR -> RGB`, `INTER_AREA`/`INTER_LINEAR` resize to `224x224`, `[0, 1]` `float32`), and MobileNetV2's `[-1, 1]` scaling is baked inside the saved `.keras` graph via `Rescaling(2.0, offset=-1.0)`.

### 5. Why train MobileNetV2 in two stages and keep `BatchNormalization` frozen during fine-tuning?
Stage 1 freezes the backbone (`training=False`) so large random-head gradients at `1e-3` LR don't destroy pretrained ImageNet filters. Stage 2 unfreezes only the top 30 layers at a 10x smaller LR (`1e-4`) while keeping `BatchNormalization` frozen so small mini-batches don't corrupt ImageNet running mean/variance statistics.

### 6. How did you handle class imbalance without leaking validation data?
We computed balanced inverse-frequency class weights (`sklearn.utils.class_weight.compute_class_weight`) strictly on `train.csv` (`src/models/transfer_model.py`), and evaluated models using **Macro-F1** and row-normalized confusion matrices so rare classes carry equal evaluation weight.

### 7. Why is raw softmax output not a reliable confidence score, and how does Temperature Scaling fix it?
Deep CNNs are frequently overconfident even on wrong or out-of-distribution inputs. We fit a single scalar temperature $T$ via golden-section search minimizing NLL on `val.csv` (`src/evaluation/calibration.py`). Because positive scaling preserves `argmax`, accuracy is unchanged while Expected Calibration Error (ECE) drops, making the `0.60` abstention threshold meaningful.

### 8. Why did you fit Temperature Scaling on `val.csv` instead of `test.csv`?
Fitting calibration on `test.csv` leaks test-set information into the serving threshold. Fitting strictly on `val.csv` preserves `test.csv` as an unbiased measure of calibrated generalization.

### 9. How does Grad-CAM work on nested MobileNetV2 models in Keras, and why do we need it?
Grad-CAM computes gradients of the target class score with respect to the last convolutional feature map (`7x7x1280`), global-average-pools them as channel importance weights, applies ReLU, and overlays the heatmap on the leaf (`src/evaluation/gradcam.py`). Visually, it verifies the model attends to necrotic/chlorotic leaf lesions rather than PlantVillage's lab background.

### 10. Why does `predict()` return `"Unknown / Low Confidence"` below threshold `0.60`?
Softmax classifiers are closed-world and must always sum to `1.0` across the 10 classes—even on a picture of a shoe or soil. Abstaining below calibrated `0.60` protects farmers from confident false diagnoses while still logging `raw_top_class` and Top-3 candidates for review.

### 11. What is the biggest generalization weakness of PlantVillage models, and how did you mitigate it?
PlantVillage uses clean laboratory backgrounds, so accuracy drops on cluttered field photos. We mitigate this via photometric/geometric augmentation (`brightness`, `contrast`, `zoom`, `rotation`, `flips`), uncertainty abstention, and our Hindsight Memory feedback loop that collects and retrains on real field misclassifications.

### 12. What is catastrophic forgetting in hindsight retraining, and how does `retrain.py` prevent it?
Fine-tuning solely on a small batch of recent user corrections causes the network to overwrite weights for the remaining classes. `src/memory/retrain.py` mixes approved corrections with a stratified **experience replay** sample from `train.csv` (`replay_ratio: 2.0`), freezes `BatchNormalization`, and uses a low LR (`5e-5`).

### 13. How do you protect the retraining loop against wrong or malicious user feedback?
Submitted wrong-prediction corrections enter SQLite with `reviewer_status = 'pending'`, require human approval in the History Review Queue (`1_History_and_Analytics.py`), enforce a valid class allowlist and minimum correction count (`min_approved_corrections: 5`), and pass through a strict holdout `test.csv` non-regression promotion gate.

### 14. Why use `@st.cache_resource` in Streamlit and session fingerprinting for logging?
Streamlit reruns the Python script top-to-bottom on every widget click. `@st.cache_resource` loads the model once per server process, and `st.session_state` upload fingerprinting ensures adjusting the threshold slider doesn't insert duplicate rows into SQLite.

### 15. How do you ensure reproducibility and production readiness across machines?
All paths and hyperparameters live in `configs/config.yaml`, seeds are synchronized across Python/NumPy/TensorFlow, every run logs its Git SHA to `reports/experiments.csv`, Ruff + `pytest --cov` + pre-commit hooks gate code quality, and a non-root `Dockerfile` + GitHub Actions CI workflow package the system cleanly.
