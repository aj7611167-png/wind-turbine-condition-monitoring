# Wind Turbine Fault Detection and Condition Monitoring Using Machine Learning

A complete, end-to-end condition monitoring and fault detection pipeline built on high-frequency (`40 kHz`) vibration signals from the **NREL Gearbox Reliability Collaborative (GRC) Vibration Condition Monitoring Benchmarking Dataset (`738.zip`)**, featuring automated inspection, reproducible cleaning, EDA, zero-leakage feature engineering, supervised & unsupervised ML evaluation, CSV prediction inference, and an interactive 7-page Streamlit + Plotly industrial dashboard.

## Acknowledgement & License Notice
In accordance with `WindTurbineConditionMonitoringLicenseInfo.txt`:
> Data provided by the **U.S. Department of Energy (DOE) / National Renewable Energy Laboratory (NREL)** Gearbox Reliability Collaborative (GRC) Vibration Condition Monitoring Benchmarking Datasets (`738.zip`).

---

## Project Structure

```text
wind-turbine-condition-monitoring/
├── 738.zip                              # Original raw archive (preserved untouched)
├── dashboard/
│   ├── app.py                           # Main Streamlit entrypoint (streamlit run dashboard/app.py)
│   ├── data_loader.py                   # Cached artifact & dataset loaders
│   ├── pages_impl.py                    # 7 interactive Plotly dashboard pages
│   └── styles.py                        # Industrial dark theme & Plotly helpers
├── data/
│   ├── raw/                             # Extracted .mat files (Healthy/H1-H10, Damaged/D1-D10), PDF, License
│   ├── cleaned/                         # Cleaned 100 Hz envelopes, 1s windows, outlier & cleaning audits
│   ├── processed/                       # 1s/2s base & engineered feature CSVs + manifests
│   └── samples/                         # Held-out test sample CSVs (H9, H10, D9, D10) for live upload demos
├── models/
│   ├── best_pipeline.joblib             # Final RandomForest pipeline (VarianceThreshold + StandardScaler + RF)
│   ├── isolation_forest_healthy.joblib  # Unsupervised Isolation Forest trained strictly on Healthy H1-H8
│   ├── model_metadata.json              # Selected config, Healthy baseline stats, thresholds, metrics
│   └── all_models_cv_results.json       # Full 4-fold StratifiedGroupKFold CV & held-out test benchmarks
├── reports/
│   ├── data_cleaning_report.md          # Phase 2 data cleaning & outlier retention report
│   ├── eda_report.md                    # Phase 3 exploratory data analysis report
│   ├── model_evaluation_report.md       # Phase 5 model comparison & limitation report
│   └── figures/                         # 10 saved PNG analysis & evaluation charts
├── src/
│   ├── 00_extract_dataset.py            # Phase 1a: Non-destructive archive extraction
│   ├── 01_inspect_data.py               # Phase 1b: Recording & channel audit
│   ├── 02_build_features.py             # Base 152-feature dataset builder
│   ├── 02_clean_data.py                 # Phase 2: Reproducible cleaning & outlier audit
│   ├── 03_eda.py                        # Phase 3: EDA visualizations & summary JSON
│   ├── 04_engineer_features.py          # Phase 4: Extended 222 + causal temporal feature builder
│   ├── 05_train_evaluate.py             # Phase 5: Grouped CV, model comparison, final refit & test eval
│   ├── 06_generate_sample_csvs.py       # Phase 6: Export held-out sample CSVs
│   ├── features.py                      # Shared deterministic 152-feature signal conditioning module
│   ├── feature_engineering.py           # Extended intra-window, cross-sensor & causal temporal features
│   └── inference.py                     # Shared CSV schema validator, extractor & prediction pipeline
├── tests/
│   ├── test_features_and_pipeline.py    # Signal conditioning, Parseval PSD & parity unit tests
│   └── test_end_to_end.py               # End-to-end artifact, inference & Streamlit 7-page smoke tests
└── requirements.txt
```

---

## How to Run the Project

### 1. Activate Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Re-run the Full Pipeline (Optional — Artifacts Already Pre-Built)
```bash
python src/00_extract_dataset.py
python src/01_inspect_data.py
python src/02_clean_data.py
python src/02_build_features.py
python src/03_eda.py
python src/04_engineer_features.py
python src/05_train_evaluate.py
python src/06_generate_sample_csvs.py
```

### 3. Run Automated Tests
```bash
python -m pytest -v tests/
```

### 4. Launch the Interactive Streamlit Dashboard
```bash
streamlit run dashboard/app.py
```

---

## Important Dataset Scope & Limitations
1. **Binary Condition Labels Only (`N = 2` Gearboxes):** Recordings come from **one healthy gearbox** (`H1`–`H10`) and **one damaged gearbox** (`D1`–`D10`) from one `750 kW` NREL dynamometer test turbine. No per-sample labels exist across the 7 teardown failure modes, and no SCADA alarm log is included.
2. **Single Operating Condition:** All 20 recordings were collected at `22.09 rpm` main shaft speed, `1800 rpm` nominal high-speed shaft speed, and `50%` rated power.
3. **Excluded Leakage Channels:** `Speed` (incompatible encoding across units) and `Torque` (absent in Healthy recordings) are strictly excluded.
4. **Anomaly Screening Disclaimer:** Model outputs flag elevated windows as `Potential Anomaly` alongside per-sensor Healthy-baseline z-scores (`AN3`–`AN10`) as screening indicators, not confirmed mechanical failure diagnoses.
