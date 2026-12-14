"""End-to-end verification tests for Phases 2-7 (cleaning, features, models, inference, dashboard)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import CHANNELS
from src.feature_engineering import SELF_CONTAINED_FEATURE_NAMES, add_causal_recording_temporal_features
from src.inference import load_model_artifacts, run_prediction_pipeline


def test_phase2_cleaned_artifacts_exist_and_valid() -> None:
    """Cleaned parquet, audit CSV, and cleaning summary JSON must exist with 0 NaNs/Infs."""
    cleaned_dir = PROJECT_ROOT / "data" / "cleaned"
    summary = json.loads((cleaned_dir / "cleaning_summary.json").read_text(encoding="utf-8"))
    assert summary["n_recordings"] == 20
    assert summary["total_missing_nans"] == 0
    assert summary["total_infinite_values"] == 0
    assert summary["duplicate_recordings"] == []
    assert summary["duplicate_1s_windows"] == 0

    win_df = pd.read_parquet(cleaned_dir / "cleaned_windows_1s.parquet")
    assert len(win_df) == 1200
    assert not win_df.isna().any().any()

    ts_df = pd.read_parquet(cleaned_dir / "cleaned_timeseries_100hz.parquet")
    assert len(ts_df) == 120_000  # 20 recordings * 60s * 100 Hz
    assert not ts_df.isna().any().any()


def test_phase4_engineered_features_and_causal_no_future_leakage() -> None:
    """Engineered datasets must be finite, and causal lag/rolling must never depend on future rows."""
    proc_dir = PROJECT_ROOT / "data" / "processed"
    df_1s = pd.read_csv(proc_dir / "features_engineered_1s.csv")
    assert len(df_1s) == 1200
    assert all(col in df_1s.columns for col in SELF_CONTAINED_FEATURE_NAMES)

    # Verify causal temporal transformation on prefix vs full recording gives identical prefix values
    base = pd.DataFrame(
        {
            "recording_id": ["R1"] * 5,
            "window_idx": [0, 1, 2, 3, 4],
            "AN3_rms": [1.0, 2.0, 4.0, 8.0, 16.0],
            "AN8_rms": [3.0, 5.0, 7.0, 9.0, 11.0],
            "AN9_rms": [2.0, 4.0, 6.0, 8.0, 10.0],
        }
    )
    full_out = add_causal_recording_temporal_features(base, window_seconds=1.0)
    prefix_out = add_causal_recording_temporal_features(base.iloc[:3].copy(), window_seconds=1.0)
    pd.testing.assert_frame_equal(full_out.iloc[:3].reset_index(drop=True), prefix_out.reset_index(drop=True))
    assert full_out.loc[0, "AN8_rms_roc1"] == 0.0


def test_phase5_and_6_saved_models_and_sample_inference() -> None:
    """Prediction pipeline must accurately score held-out sample CSVs and reject bad schemas."""
    artifacts = load_model_artifacts()
    samples_dir = PROJECT_ROOT / "data" / "samples"

    # 1. Held-out Healthy raw CSV
    h9_df = pd.read_csv(samples_dir / "sample_healthy_H9_3s_raw.csv")
    h9_res, h9_sum = run_prediction_pipeline(h9_df, artifacts)
    assert h9_sum["n_windows_scored"] == 3
    assert h9_sum["n_normal"] == 3
    assert h9_sum["n_potential_anomalies"] == 0
    assert (h9_res["prediction_status"] == "Normal").all()

    # 2. Held-out Damaged raw CSV
    d9_df = pd.read_csv(samples_dir / "sample_damaged_D9_3s_raw.csv")
    d9_res, d9_sum = run_prediction_pipeline(d9_df, artifacts)
    assert d9_sum["n_windows_scored"] == 3
    assert d9_sum["n_potential_anomalies"] == 3
    assert (d9_res["prediction_status"] == "Potential Anomaly").all()
    assert not any("Confirmed" in s for s in d9_res["prediction_status"])

    # 3. Held-out Mixed pre-extracted feature CSV
    mix_df = pd.read_csv(samples_dir / "sample_heldout_H10_D10_features.csv")
    mix_res, mix_sum = run_prediction_pipeline(mix_df, artifacts)
    assert mix_sum["n_windows_scored"] == 20
    assert mix_sum["n_normal"] == 10
    assert mix_sum["n_potential_anomalies"] == 10

    # 4. Trailing samples dropped cleanly on non-multiple raw upload
    partial_df = pd.concat([h9_df.iloc[:40_500]], ignore_index=True)
    p_res, p_sum = run_prediction_pipeline(partial_df, artifacts)
    assert p_sum["n_windows_scored"] == 1
    assert p_sum["dropped_trailing_samples"] == 500

    # 5. Incompatible CSV rejected cleanly
    bad_df = pd.DataFrame({"foo": [1.0, 2.0], "bar": [3.0, 4.0]})
    with pytest.raises(ValueError, match="Uploaded CSV must contain"):
        run_prediction_pipeline(bad_df, artifacts)


def test_phase7_streamlit_all_7_pages_render_without_error() -> None:
    """All 7 pages of dashboard/app.py must render cleanly via Streamlit AppTest."""
    app_path = str(PROJECT_ROOT / "dashboard" / "app.py")
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception, f"Overview raised exception: {at.exception}"

    expected_pages = [
        "Overview",
        "Data Explorer",
        "Data Cleaning",
        "Turbine Monitoring",
        "Anomaly Detection",
        "Model Performance",
        "About Project",
    ]
    nav_radio = at.sidebar.radio[0]
    assert list(nav_radio.options) == expected_pages

    for page_name in expected_pages[1:]:
        nav_radio.set_value(page_name).run()
        assert not at.exception, f"Page '{page_name}' raised exception: {at.exception}"
