"""Deterministic inference input validation, feature extraction, and prediction pipeline.

Preserves exact Phase 1 functions (extract_features_for_inference_raw_df,
validate_preextracted_feature_df) and adds full Phase 6 prediction scoring
with supervised anomaly probabilities, unsupervised Isolation Forest scores,
and Healthy-baseline per-sensor (AN3-AN10) warning indicators.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features import (
    AMP_FLOOR,
    CHANNELS,
    FEATURE_NAMES,
    SAMPLING_RATE_HZ,
    segment_and_extract_recording,
    validate_feature_matrix,
)
from src.feature_engineering import (
    SELF_CONTAINED_FEATURE_NAMES,
    extract_extended_features_from_window,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def extract_features_for_inference_raw_df(
    raw_df: pd.DataFrame,
    window_samples: int,
    sampling_rate_hz: int = SAMPLING_RATE_HZ,
) -> tuple[pd.DataFrame, list[dict[str, bool]], dict[str, Any]]:
    """Validate an uploaded raw 8-channel DataFrame and extract exact 152 features per window.

    Raises ValueError on malformed schema, non-numeric columns, NaN/Inf values, or
    insufficient sample count (< window_samples).
    """
    if raw_df.empty:
        raise ValueError("Uploaded raw sensor table is empty.")

    missing_channels = [ch for ch in CHANNELS if ch not in raw_df.columns]
    if missing_channels:
        raise ValueError(f"Missing required sensor channels: {missing_channels}")

    channel_arrays: dict[str, np.ndarray] = {}
    for ch in CHANNELS:
        series = raw_df[ch]
        if not pd.api.types.is_numeric_dtype(series):
            try:
                series = pd.to_numeric(series, errors="raise")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Channel '{ch}' contains non-numeric values.") from exc
        arr = series.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Channel '{ch}' contains NaN or Inf values.")
        channel_arrays[ch] = arr

    features_df, flatline_flags, dropped_samples = segment_and_extract_recording(
        channel_arrays=channel_arrays,
        window_samples=window_samples,
        sampling_rate_hz=sampling_rate_hz,
    )
    _ = validate_feature_matrix(features_df, FEATURE_NAMES)

    any_flatline_channels = sorted(
        {ch for win_flags in flatline_flags for ch, is_flat in win_flags.items() if is_flat}
    )
    info = {
        "n_raw_rows": int(len(raw_df)),
        "n_windows": int(len(features_df)),
        "window_samples": int(window_samples),
        "dropped_trailing_samples": int(dropped_samples),
        "flatline_channels_detected": any_flatline_channels,
    }
    return features_df[list(FEATURE_NAMES)], flatline_flags, info


def validate_preextracted_feature_df(
    feature_df: pd.DataFrame,
    expected_features: tuple[str, ...] | list[str] = FEATURE_NAMES,
) -> pd.DataFrame:
    """Validate a pre-extracted feature CSV DataFrame and return exact canonical columns."""
    if feature_df.empty:
        raise ValueError("Uploaded feature table is empty.")

    missing = [col for col in expected_features if col not in feature_df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing[:5]} (total {len(missing)})")

    ordered = feature_df[list(expected_features)].copy()
    for col in expected_features:
        if not pd.api.types.is_numeric_dtype(ordered[col]):
            try:
                ordered[col] = pd.to_numeric(ordered[col], errors="raise")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Feature column '{col}' contains non-numeric values.") from exc

    _ = validate_feature_matrix(ordered, expected_features)
    return ordered


def load_model_artifacts(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Load saved classifier pipeline, Healthy Isolation Forest, and metadata JSON."""
    meta_path = models_dir / "model_metadata.json"
    pipe_path = models_dir / "best_pipeline.joblib"
    if_path = models_dir / "isolation_forest_healthy.joblib"
    if not meta_path.exists() or not pipe_path.exists():
        raise FileNotFoundError(
            f"Trained model artifacts not found in {models_dir}. Run src/05_train_evaluate.py first."
        )
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    best_pipeline = joblib.load(pipe_path)
    iforest_pipeline = joblib.load(if_path) if if_path.exists() else None
    return {
        "metadata": metadata,
        "best_pipeline": best_pipeline,
        "iforest_pipeline": iforest_pipeline,
    }


def extract_model_features_from_raw_df(
    raw_df: pd.DataFrame,
    window_samples: int,
    expected_features: list[str],
    sampling_rate_hz: int = SAMPLING_RATE_HZ,
) -> tuple[pd.DataFrame, list[dict[str, bool]], dict[str, Any]]:
    """Extract either 152 base or 222 extended features from raw 8-channel DataFrame."""
    if list(expected_features) == list(FEATURE_NAMES):
        return extract_features_for_inference_raw_df(
            raw_df=raw_df,
            window_samples=window_samples,
            sampling_rate_hz=sampling_rate_hz,
        )

    if list(expected_features) != list(SELF_CONTAINED_FEATURE_NAMES):
        raise ValueError(
            f"Unsupported feature schema of length {len(expected_features)} in model_metadata.json."
        )

    if raw_df.empty:
        raise ValueError("Uploaded raw sensor table is empty.")

    missing_channels = [ch for ch in CHANNELS if ch not in raw_df.columns]
    if missing_channels:
        raise ValueError(f"Missing required sensor channels: {missing_channels}")

    channel_arrays: dict[str, np.ndarray] = {}
    for ch in CHANNELS:
        series = raw_df[ch]
        if not pd.api.types.is_numeric_dtype(series):
            try:
                series = pd.to_numeric(series, errors="raise")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Channel '{ch}' contains non-numeric values.") from exc
        arr = series.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Channel '{ch}' contains NaN or Inf values.")
        channel_arrays[ch] = arr

    total_samples = len(raw_df)
    if total_samples < window_samples:
        raise ValueError(
            f"Signal has {total_samples} samples, fewer than required window_samples={window_samples}."
        )

    n_windows = total_samples // window_samples
    dropped_samples = total_samples - (n_windows * window_samples)
    rows: list[dict[str, float]] = []
    flatline_flags: list[dict[str, bool]] = []
    for win_idx in range(n_windows):
        s0 = win_idx * window_samples
        s1 = s0 + window_samples
        win_slice = {ch: channel_arrays[ch][s0:s1] for ch in CHANNELS}
        feat_row, flat_flags = extract_extended_features_from_window(
            win_slice, sampling_rate_hz=sampling_rate_hz
        )
        rows.append(feat_row)
        flatline_flags.append(flat_flags)

    features_df = pd.DataFrame(rows)[list(SELF_CONTAINED_FEATURE_NAMES)]
    _ = validate_feature_matrix(features_df, SELF_CONTAINED_FEATURE_NAMES)

    any_flatline_channels = sorted(
        {ch for win_flags in flatline_flags for ch, is_flat in win_flags.items() if is_flat}
    )
    info = {
        "n_raw_rows": int(total_samples),
        "n_windows": int(n_windows),
        "window_samples": int(window_samples),
        "dropped_trailing_samples": int(dropped_samples),
        "flatline_channels_detected": any_flatline_channels,
    }
    return features_df, flatline_flags, info


def compute_sensor_warning_indicators(
    features_df: pd.DataFrame,
    healthy_baseline: dict[str, dict[str, dict[str, float]]],
) -> pd.DataFrame:
    """Compute Healthy-baseline (H1-H8) RMS/kurtosis/crest z-scores and warning badges per window."""
    records: list[dict[str, object]] = []
    for idx in range(len(features_df)):
        row = features_df.iloc[idx]
        ch_max_z: dict[str, float] = {}
        elevated_sensors: list[str] = []
        warning_sensors: list[str] = []

        for ch in CHANNELS:
            rms_stats = healthy_baseline[ch]["rms"]
            kurt_stats = healthy_baseline[ch]["kurtosis_excess"]
            crest_stats = healthy_baseline[ch]["crest_factor"]

            z_rms = abs(float(row[f"{ch}_rms"]) - rms_stats["mean"]) / max(rms_stats["std"], AMP_FLOOR)
            z_kurt = abs(float(row[f"{ch}_kurtosis_excess"]) - kurt_stats["mean"]) / max(kurt_stats["std"], AMP_FLOOR)
            z_crest = abs(float(row[f"{ch}_crest_factor"]) - crest_stats["mean"]) / max(crest_stats["std"], AMP_FLOOR)

            peak_z = max(z_rms, z_kurt, z_crest)
            ch_max_z[ch] = peak_z
            if peak_z >= 3.0:
                elevated_sensors.append(f"{ch} (|z|={peak_z:.1f})")
            elif peak_z >= 2.0:
                warning_sensors.append(f"{ch} (|z|={peak_z:.1f})")

        top_ch = max(ch_max_z, key=ch_max_z.get)
        max_z_overall = ch_max_z[top_ch]
        if elevated_sensors:
            badge = "High Vibration Alert (|z| >= 3.0)"
        elif warning_sensors:
            badge = "Elevated Watch (|z| >= 2.0)"
        else:
            badge = "Within Healthy Baseline"

        records.append(
            {
                "max_sensor_z": round(float(max_z_overall), 2),
                "top_deviating_sensor": top_ch,
                "sensor_warning_level": badge,
                "flagged_sensors": ", ".join(elevated_sensors + warning_sensors) if (elevated_sensors or warning_sensors) else "None",
            }
        )
    return pd.DataFrame(records)


def run_prediction_pipeline(
    uploaded_df: pd.DataFrame,
    artifacts: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run full Phase 6 inference on either a Raw Sensor CSV (AN3-AN10) or Pre-Extracted Feature CSV."""
    if artifacts is None:
        artifacts = load_model_artifacts()

    metadata = artifacts["metadata"]
    best_pipe = artifacts["best_pipeline"]
    iforest_pipe = artifacts.get("iforest_pipeline")

    expected_features = metadata["feature_names"]
    win_samples = int(metadata["window_samples"])
    sampling_rate = int(metadata["sampling_rate_hz"])
    threshold = float(metadata.get("decision_threshold", 0.5))

    has_expected_features = all(col in uploaded_df.columns for col in expected_features)
    has_raw_channels = all(ch in uploaded_df.columns for ch in CHANNELS)

    if has_expected_features:
        input_mode = "Pre-Extracted Feature CSV"
        features_df = validate_preextracted_feature_df(uploaded_df, expected_features=expected_features)
        flatline_flags = [{ch: False for ch in CHANNELS} for _ in range(len(features_df))]
        extract_info: dict[str, Any] = {
            "n_raw_rows": int(len(uploaded_df)),
            "n_windows": int(len(features_df)),
            "window_samples": win_samples,
            "dropped_trailing_samples": 0,
            "flatline_channels_detected": [],
        }
    elif has_raw_channels:
        input_mode = "Raw 8-Channel Vibration CSV (40 kHz)"
        features_df, flatline_flags, extract_info = extract_model_features_from_raw_df(
            raw_df=uploaded_df,
            window_samples=win_samples,
            expected_features=expected_features,
            sampling_rate_hz=sampling_rate,
        )
    else:
        raise ValueError(
            "Uploaded CSV must contain either all 8 raw vibration channels "
            f"({list(CHANNELS)}) with at least {win_samples:,} rows, OR all {len(expected_features)} "
            "pre-extracted feature columns."
        )

    x_mat = features_df[expected_features].to_numpy(dtype=np.float64)
    probs = best_pipe.predict_proba(x_mat)[:, 1]
    preds = (probs >= threshold).astype(int)

    # Unsupervised Isolation Forest anomaly score (higher = more anomalous)
    if iforest_pipe is not None:
        if_scores = -iforest_pipe.score_samples(x_mat)
        p95_thr = float(metadata["iforest_thresholds"]["p95_warning"])
        p99_thr = float(metadata["iforest_thresholds"]["p99_anomaly"])
        if_status = np.where(
            if_scores >= p99_thr,
            "Potential Anomaly (>p99)",
            np.where(if_scores >= p95_thr, "Elevated Watch (p95-p99)", "Normal"),
        )
    else:
        if_scores = np.full(len(x_mat), np.nan)
        if_status = np.array(["Unavailable"] * len(x_mat))

    # Sensor warning indicators relative to H1-H8 Healthy baseline
    sensor_warnings_df = compute_sensor_warning_indicators(
        features_df=features_df,
        healthy_baseline=metadata["healthy_baseline_stats"],
    )

    # Preserve optional metadata columns (e.g., recording_id) if provided in feature CSV
    out_df = pd.DataFrame(
        {
            "window_idx": np.arange(len(features_df), dtype=int),
            "prediction_status": np.where(preds == 1, "Potential Anomaly", "Normal"),
            "anomaly_probability": np.round(probs, 6),
            "iforest_anomaly_score": np.round(if_scores, 6),
            "iforest_status": if_status,
            "any_flatline_sensor": [any(wf.values()) for wf in flatline_flags],
        }
    )
    for col in ["recording_id", "window_idx"]:
        if col in uploaded_df.columns and len(uploaded_df) == len(out_df) and col == "recording_id":
            out_df.insert(0, "recording_id", uploaded_df["recording_id"].values)

    # Append key RMS channels & sensor warning indicators
    for ch in ("AN3", "AN8", "AN9"):
        out_df[f"{ch}_rms"] = np.round(features_df[f"{ch}_rms"].to_numpy(dtype=float), 4)
    out_df = pd.concat([out_df, sensor_warnings_df], axis=1)

    n_total = len(out_df)
    n_anom = int((preds == 1).sum())
    n_norm = n_total - n_anom
    mean_prob = float(np.mean(probs))

    summary = {
        "input_mode": input_mode,
        "model_used": metadata["selected_model"],
        "n_windows_scored": n_total,
        "n_normal": n_norm,
        "n_potential_anomalies": n_anom,
        "anomaly_rate_pct": round(n_anom / max(n_total, 1) * 100.0, 2),
        "mean_anomaly_probability": round(mean_prob, 4),
        "overall_assessment": (
            "Potential Anomaly Detected — Inspection Recommended"
            if mean_prob >= threshold
            else "Normal Operating Vibration Pattern"
        ),
        **extract_info,
    }
    return out_df, summary
