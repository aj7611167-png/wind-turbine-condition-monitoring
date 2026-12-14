# Model Evaluation Report — Wind Turbine Gearbox Fault Detection (NREL `738.zip`)

> **Training & Evaluation Script:** [05_train_evaluate.py](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/src/05_train_evaluate.py)  
> **Saved Artifacts:** [best_pipeline.joblib](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/models/best_pipeline.joblib), [isolation_forest_healthy.joblib](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/models/isolation_forest_healthy.joblib), [model_metadata.json](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/models/model_metadata.json), [all_models_cv_results.json](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/models/all_models_cv_results.json)

---

## 1. Validation Design & Zero-Leakage Protocol

- **Development Set (16 recordings, 80%):** `H1`–`H8` (`Healthy = 0`) and `D1`–`D8` (`Damaged = 1`) → `960` `1s` windows or `480` `2s` windows.
- **Outer Held-Out Test Set (4 recordings, 20%):** `H9, H10` (`Healthy = 0`) and `D9, D10` (`Damaged = 1`) → `240` `1s` windows or `120` `2s` windows.
- **Cross-Validation:** 4-fold `StratifiedGroupKFold(n_splits=4)` grouped strictly by `recording_id` so windows from the same 1-minute recording never appear in both training and validation folds.
- **Preprocessing inside every fold:** `VarianceThreshold(threshold=0.0)` → `StandardScaler()` → Classifier (`random_state=42`).
- **XGBoost Runtime Note:** On this macOS host, `xgboost` failed to load `libomp.dylib` (`brew` is not installed). Per project rules, this runtime gap is reported honestly and scikit-learn's native `GradientBoostingClassifier` and `HistGradientBoostingClassifier` were benchmarked alongside `RandomForest`, `ExtraTrees`, `SVM_RBF`, and `IsolationForest`.

---

## 2. Development Cross-Validation Results (16 Recordings, 4-Fold Grouped CV)

### 2.1 Controlled Window-Size & Feature-Set Comparison

| Window Size | Feature Set | Model | Window Accuracy | Window F1 | Window ROC-AUC | Primary Recording Accuracy |
|---|---|---|---|---|---|---|
| `1s` (`40,000`) | `base_152` | `RandomForest` | `1.0000` | `1.0000` | `1.0000` | `1.0000` (`16/16`) |
| `1s` (`40,000`) | `base_152` | `ExtraTrees` | `1.0000` | `1.0000` | `1.0000` | `1.0000` (`16/16`) |
| `1s` (`40,000`) | `base_152` | `SVM_RBF` | `1.0000` | `1.0000` | `1.0000` | `1.0000` (`16/16`) |
| `1s` (`40,000`) | `base_152` | `GradientBoosting` | `1.0000` | `1.0000` | `1.0000` | `1.0000` (`16/16`) |
| `1s` (`40,000`) | `base_152` | `HistGradientBoosting` | `1.0000` | `1.0000` | `1.0000` | `1.0000` (`16/16`) |
| `1s` (`40,000`) | `engineered_222` | **`RandomForest` (Selected)** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000` (`16/16`)** |
| `1s` (`40,000`) | `engineered_222` | `ExtraTrees` | `1.0000` | `1.0000` | `1.0000` | `1.0000` (`16/16`) |
| `1s` (`40,000`) | `engineered_222` | `SVM_RBF` | `1.0000` | `1.0000` | `1.0000` | `1.0000` (`16/16`) |
| `1s` (`40,000`) | `engineered_222` | `GradientBoosting` | `1.0000` | `1.0000` | `1.0000` | `1.0000` (`16/16`) |
| `1s` (`40,000`) | `engineered_222` | `HistGradientBoosting` | `1.0000` | `1.0000` | `1.0000` | `1.0000` (`16/16`) |
| `2s` (`80,000`) | `engineered_222` | `RandomForest` / `ExtraTrees` / `GradientBoosting` | `1.0000` | `1.0000` | `1.0000` | `1.0000` (`16/16`) |
| `2s` (`80,000`) | `engineered_222` | `SVM_RBF` | `0.9979` | `0.9979` | `1.0000` | `1.0000` (`16/16`) |
| `2s` (`80,000`) | `engineered_222` | `HistGradientBoosting` | `0.9979` | `0.9979` | `0.9979` | `1.0000` (`16/16`) |

- **Selection Decision (Pre-Test):** On `1s` windows, all 5 supervised models achieved `1.0000` OOF CV F1 and `1.0000` recording accuracy, outperforming `2s` (`SVM_RBF` and `HistGradientBoosting` at `0.9979`) while providing 2× finer temporal resolution and requiring half the minimum CSV upload length (`40,000` vs. `80,000` samples). `RandomForest` with `engineered_222` self-contained features was selected for fast, interpretable tree importances and deterministic inference.
- **Unsupervised Baseline (`IsolationForest`, trained strictly on Healthy `H1`–`H8` per fold):** `1s engineered_222` OOF `ROC-AUC = 1.0000`, `Accuracy@p95 = 0.9750`, `F1@p95 = 0.9756` (`TN=456, FP=24, FN=0, TP=480`).

---

## 3. Single Held-Out Test Evaluation (`H9, H10, D9, D10` — `240` `1s` Windows)

| Model | Type | Window Accuracy | Precision | Recall | F1-Score | ROC-AUC | Confusion Matrix (`TN/FP/FN/TP`) | Recording Accuracy |
|---|---|---|---|---|---|---|---|---|
| **`RandomForest` (Selected)** | Supervised | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `120 / 0 / 0 / 120` | `1.0000` (`4/4`) |
| `ExtraTrees` | Supervised | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `120 / 0 / 0 / 120` | `1.0000` (`4/4`) |
| `SVM_RBF` | Supervised | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `120 / 0 / 0 / 120` | `1.0000` (`4/4`) |
| `GradientBoosting` | Supervised | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `120 / 0 / 0 / 120` | `1.0000` (`4/4`) |
| `HistGradientBoosting` | Supervised | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `120 / 0 / 0 / 120` | `1.0000` (`4/4`) |
| `IsolationForest` (Healthy-only `H1`–`H8`) | Unsupervised | `0.9167` | `0.8571` | `1.0000` | `0.9231` | `1.0000` | `100 / 20 / 0 / 120` | — |

- **Interpretation of Unsupervised `IsolationForest` (`FP=20` at `p95`):** Even though `IsolationForest` achieves `ROC-AUC = 1.0000` (complete ranking separation between `H9/H10` and `D9/D10`), calibrating the threshold strictly at the 95th percentile of `H1`–`H8` (`0.4809`) yields `20` false positives in `H9/H10` due to subtle session-to-session drift across sequential recordings. Meanwhile, all `120` Damaged windows (`D9/D10`) are detected (`100%` recall).

---

## 4. Top Feature Importances (`RandomForest`)

Top informative vibration and cross-sensor features include:
- `AN7_spectral_centroid_hz` (`0.0200`)
- `AN6_diff_rms` (`0.0200`)
- `AN7_subwin_rms_mean` (`0.0200`)
- `AN8_min_ac` (`0.0200`)
- `ratio_AN8_to_AN3_rms` (`0.0200`)
- `AN7_spectral_bandwidth_hz` (`0.0167`)
- `AN8_spectral_centroid_hz` (`0.0167`)
- `AN9_spectral_entropy` (`0.0167`)
- `AN5_max_ac` (`0.0167`)
- `AN5_subwin_rms_mean` (`0.0167`)

- **Visuals:** [09_model_comparison.png](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/reports/figures/09_model_comparison.png), [10_confusion_and_importance.png](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/reports/figures/10_confusion_and_importance.png)

---

## 5. Statistical & Generalization Limitations

1. **Two Physical Gearboxes (`N = 2`):** Because `H1`–`H10` come from one healthy unit and `D1`–`D10` from one damaged unit, `100%` classification accuracy proves reliable discrimination between these two specific dynamometer units across disjoint 1-minute recordings—**not** generalizable fleet accuracy across unseen turbine designs or variable wind/load profiles.
2. **Single Steady Operating Point:** All recordings were collected at `22.09 rpm` main shaft, `1800 rpm` nominal HSS, and `50%` rated power.
3. **Screening Indicators Only:** Predictions label elevated windows as `Potential Anomaly` rather than confirmed mechanical failure diagnoses.
