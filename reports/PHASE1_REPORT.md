# Phase 1 Verification Report: Extraction, Validation, Preprocessing & Feature Engineering

> **Phase Status:** Phase 1 Complete — **No ML models trained, no hyperparameter tuning performed, and no Streamlit dashboard built.** Original dataset [738.zip](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/738.zip) (`2,945,901,107 bytes`, modified `Dec 6 10:21`) remains untouched.

---

## 1. Archive Extraction Results (`data/raw/`)

Executed [00_extract_dataset.py](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/src/00_extract_dataset.py) against `738.zip` (`2.74 GiB` / `2,945,901,107 bytes`). Every file extracted cleanly with `0` errors and exact byte-size verification against the inner ZIP headers:

- **Documentation & License (`2` files):**
  - `data/raw/Vibration Condition Monitoring Benchmarking Datasets.pdf`: `606,903 bytes`
  - `data/raw/WindTurbineConditionMonitoringLicenseInfo.txt`: `536 bytes`
- **Healthy Recordings (`10` files, `Healthy/H1.mat`–`H10.mat`):**
  - `H1.mat`: `139,727,420 bytes` (`133.25 MB`)
  - `H2.mat`: `139,720,493 bytes` (`133.25 MB`)
  - `H3.mat`: `139,706,117 bytes` (`133.23 MB`)
  - `H4.mat`: `139,684,931 bytes` (`133.21 MB`)
  - `H5.mat`: `139,686,390 bytes` (`133.22 MB`)
  - `H6.mat`: `139,687,522 bytes` (`133.22 MB`)
  - `H7.mat`: `139,683,371 bytes` (`133.21 MB`)
  - `H8.mat`: `139,674,018 bytes` (`133.20 MB`)
  - `H9.mat`: `139,664,840 bytes` (`133.19 MB`)
  - `H10.mat`: `139,652,774 bytes` (`133.18 MB`)
- **Damaged Recordings (`10` files, `Damaged/D1.mat`–`D10.mat`):**
  - `D1.mat`: `154,788,706 bytes` (`147.62 MB`)
  - `D2.mat`: `154,826,304 bytes` (`147.65 MB`)
  - `D3.mat`: `154,835,466 bytes` (`147.66 MB`)
  - `D4.mat`: `154,861,150 bytes` (`147.69 MB`)
  - `D5.mat`: `154,868,382 bytes` (`147.69 MB`)
  - `D6.mat`: `154,879,135 bytes` (`147.70 MB`)
  - `D7.mat`: `154,869,671 bytes` (`147.70 MB`)
  - `D8.mat`: `154,884,677 bytes` (`147.71 MB`)
  - `D9.mat`: `154,905,721 bytes` (`147.73 MB`)
  - `D10.mat`: `154,914,641 bytes` (`147.74 MB`)
- **Total extracted files:** `22` files (`20` `.mat` recordings + `1` PDF + `1` license text file).

---

## 2. Recording Dimensions, Channels & Data-Quality Findings

Executed [01_inspect_data.py](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/src/01_inspect_data.py) and [02_build_features.py](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/src/02_build_features.py), producing [recording_inspection.csv](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/data/processed/recording_inspection.csv), [channel_summary.csv](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/data/processed/channel_summary.csv), and [phase1_feature_manifest.json](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/data/processed/phase1_feature_manifest.json):

- **Dimensions & Sampling:** Every signal in all `20` recordings has shape `(2400000, 1)` (`float64`), corresponding to `60.0 s` at `40,000 Hz` (`10` minutes Healthy + `10` minutes Damaged).
- **Units & Channel Availability (`AN3`–`AN10`):** All `8` shared vibration channels (`AN3`–`AN10`, units $\text{m/s}^2$ per NREL PDF Table 3) are present, `float64`, and complete across all `20` recordings (`missing_shared_channels = None`).
- **Excluded Channels Confirmed (`Speed`, `Torque`):**
  - `Speed` is present in all `20` files, but encoded incompatibly (`speed_mean` ~`0.092` in `H1`–`H10` vs. `1799.68`–`1800.98 rpm` in `D1`–`D10`).
  - `Torque` is present only in `Damaged/D1`–`D10` (`has_torque = True`, mean `150.35`–`151.92`) and absent in `Healthy/H1`–`H10` (`has_torque = False`).
  - Both `Speed` and `Torque` are strictly excluded from all feature vectors.
- **Data Quality:**
  - `0` NaN values and `0` Inf values across all channels in all `20` `.mat` files.
  - `0` flatline / constant-signal windows detected across either window size (`1s` or `2s`).
  - Non-zero static DC offsets exist in raw channels (e.g., `AN9` `mean_dc` is `-0.3792 ± 0.0002` in Healthy vs. `-0.0838 ± 0.0023` in Damaged), justifying the anchored per-window DC-centering step.
  - Within-recording stationarity (six 10-second chunks per recording) is high (`within_rec_10s_rms_cv_pct` means range `0.49%–0.77%` in Healthy and `0.17%–0.39%` in Damaged).
  - Across sequential recordings, subtle monotonic drift appears (e.g., `AN8` `rms_ac` increases from `7.5640` in `D1` to `8.3378` in `D10`, while `AN9` `rms_ac` shifts from `2.1300` in `H1` to `1.9520` in `H10`), supporting holding out `H9, H10, D9, D10` as the outer test set.

---

## 3. Generated Feature Datasets (`data/processed/`)

Implemented deterministic feature extraction in [features.py](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/src/features.py), shared inference raw-input validation/extraction in [inference.py](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/src/inference.py), and dataset generation in [02_build_features.py](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/src/02_build_features.py):

| Dataset | Window Length | Stride (Overlap) | Windows / Recording | Total Rows | Total Cols (`meta + features`) | Feature Cols | Class Distribution (`Healthy` / `Damaged`) | File Size | Flatline Windows | Dropped Trailing Samples |
|---|---|---|---|---|---|---|---|---|---|---|
| [features_1s.csv](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/data/processed/features_1s.csv) | `1.0 s` (`40,000`) | `40,000` (`0%`) | `60` | `1,200` | `158` (`6 + 152`) | `152` | `600` / `600` (`480` dev / `120` test per class planned) | `3,448,368 bytes` | `0` | `0` |
| [features_2s.csv](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/data/processed/features_2s.csv) | `2.0 s` (`80,000`) | `80,000` (`0%`) | `30` | `600` | `158` (`6 + 152`) | `152` | `300` / `300` | `1,725,086 bytes` | `0` | `0` |

- Metadata columns preserved for grouped splitting: `recording_id`, `window_idx`, `start_sample`, `end_sample`, `label`, `label_name`.
- Nested correlation note: The `1,200` (`1s`) and `600` (`2s`) rows remain correlated observations nested within `20` recordings from `2` physical gearboxes.

---

## 4. Automated Verification Test Results

Executed `pytest -v` on [test_features_and_pipeline.py](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/tests/test_features_and_pipeline.py); full log saved in [phase1_test_results.txt](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/reports/phase1_test_results.txt):

- **Result:** **`13 passed, 0 failed, 0 skipped`** in `1.34s`.
- Verified checks:
  - `test_exact_152_features_and_canonical_order[40000]` & `[80000]` — PASSED
  - `test_deterministic_repeated_extraction` — PASSED
  - `test_psd_integration_parseval_consistency[40000]` & `[80000]` — PASSED
  - `test_constant_signals_with_zero_and_nonzero_dc_offsets[0.0 | 5.0 | -42.5 | 1000000.0]` — PASSED
  - `test_low_amplitude_valid_signal` (`1e-8` amplitude) — PASSED
  - `test_low_amplitude_valid_signal_with_substantial_dc_offset` (`1e4 + 1e-8 * sin`) — PASSED
  - `test_training_and_inference_feature_parity` — PASSED
  - `test_malformed_inference_inputs_rejected` — PASSED

---

## 5. Deviations from Approved Plan

1. **CSV storage instead of Parquet:** `pyarrow` is not installed in `.venv`, so `features_1s.csv` and `features_2s.csv` were saved as standard CSV files (`float64` precision) rather than `.parquet` files. All schema, feature names, and values match the plan identically.
2. **Phase-1-scoped `src/inference.py`:** Created [inference.py](file:///Users/ayushjha/Desktop/wind-turbine-condition-monitoring/src/inference.py) containing only raw-CSV/feature-CSV schema validation and deterministic feature extraction (with no model loading and no Streamlit UI) so that `test_training_and_inference_feature_parity` verifies the actual shared inference extraction path.
