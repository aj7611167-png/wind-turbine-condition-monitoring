"""Phase 4: Extended zero-leakage feature engineering for vibration windows.

Builds on src/features.py (152 canonical time + spectral features) by adding:
  1. Intra-window sub-window rolling mean/std/min/max (0.1 s = 4,000-sample blocks),
     DC-centered min/max, intra-window rate-of-change (diff_rms), and zero-crossing rate
     for all 8 channels (64 features -> 216 self-contained window features).
  2. Physics-informed cross-sensor ratios and asymmetries (6 features -> 222 total
     self-contained features that work identically on single-window CSV uploads).
  3. Causal recording-level temporal/lag features (elapsed_sec, backward-only lag-1,
     rate-of-change, and causal 3-window rolling mean/std grouped strictly by recording_id)
     exported to engineered dataset CSVs for multi-window time-series analysis.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from src.features import (
    AMP_FLOOR,
    CHANNELS,
    FEATURE_NAMES as BASE_152_FEATURES,
    SAMPLING_RATE_HZ,
    condition_window_channel,
    extract_features_from_window,
)

INTRA_WINDOW_EXTRA_NAMES: tuple[str, ...] = (
    "min_ac",
    "max_ac",
    "subwin_rms_mean",
    "subwin_rms_std",
    "subwin_rms_min",
    "subwin_rms_max",
    "diff_rms",
    "zero_crossing_rate",
)

CROSS_SENSOR_FEATURE_NAMES: tuple[str, ...] = (
    "ratio_AN9_to_AN4_rms",
    "ratio_AN8_to_AN3_rms",
    "ratio_hss_to_lss_rms",
    "diff_AN8_AN9_rms",
    "diff_AN3_AN4_rms",
    "mean_all_channels_rms",
)

SELF_CONTAINED_FEATURE_NAMES: tuple[str, ...] = (
    BASE_152_FEATURES
    + tuple(f"{ch}_{feat}" for ch in CHANNELS for feat in INTRA_WINDOW_EXTRA_NAMES)
    + CROSS_SENSOR_FEATURE_NAMES
)


def extract_intra_window_extra(raw_signal: np.ndarray, sampling_rate_hz: int = SAMPLING_RATE_HZ) -> dict[str, float]:
    """Compute intra-window min/max, 0.1s sub-window rolling RMS stats, diff_rms, and ZCR."""
    x_c, is_flatline, _, _ = condition_window_channel(raw_signal)
    if is_flatline:
        return {name: 0.0 for name in INTRA_WINDOW_EXTRA_NAMES}

    subwin_n = max(1, sampling_rate_hz // 10)  # 0.1s = 4,000 samples
    n_sub = max(1, x_c.size // subwin_n)
    usable = n_sub * subwin_n
    blocks = x_c[:usable].reshape(n_sub, subwin_n)
    sub_rms = np.sqrt(np.mean(blocks * blocks, axis=1))

    diffs = np.diff(x_c)
    diff_rms = float(np.sqrt(np.mean(diffs * diffs))) if diffs.size > 0 else 0.0
    # Zero-crossing rate on non-flatline centered signal
    signs = x_c >= 0.0
    zcr = float(np.mean(signs[1:] != signs[:-1])) if x_c.size > 1 else 0.0

    return {
        "min_ac": float(np.min(x_c)),
        "max_ac": float(np.max(x_c)),
        "subwin_rms_mean": float(np.mean(sub_rms)),
        "subwin_rms_std": float(np.std(sub_rms)),
        "subwin_rms_min": float(np.min(sub_rms)),
        "subwin_rms_max": float(np.max(sub_rms)),
        "diff_rms": diff_rms,
        "zero_crossing_rate": zcr,
    }


def compute_cross_sensor_features(base_row: Mapping[str, float]) -> dict[str, float]:
    """Compute gearbox-stage cross-sensor ratios and asymmetries from per-channel RMS."""
    eps = 1e-12
    rms_vals = {ch: float(base_row[f"{ch}_rms"]) for ch in CHANNELS}
    hss_sum = rms_vals["AN7"] + rms_vals["AN8"] + rms_vals["AN9"]
    lss_sum = rms_vals["AN3"] + rms_vals["AN4"] + rms_vals["AN5"]
    return {
        "ratio_AN9_to_AN4_rms": rms_vals["AN9"] / max(rms_vals["AN4"], eps),
        "ratio_AN8_to_AN3_rms": rms_vals["AN8"] / max(rms_vals["AN3"], eps),
        "ratio_hss_to_lss_rms": hss_sum / max(lss_sum, eps),
        "diff_AN8_AN9_rms": rms_vals["AN8"] - rms_vals["AN9"],
        "diff_AN3_AN4_rms": rms_vals["AN3"] - rms_vals["AN4"],
        "mean_all_channels_rms": float(np.mean(list(rms_vals.values()))),
    }


def extract_extended_features_from_window(
    channel_arrays: Mapping[str, np.ndarray],
    sampling_rate_hz: int = SAMPLING_RATE_HZ,
) -> tuple[dict[str, float], dict[str, bool]]:
    """Extract all 222 self-contained features (152 base + 64 intra-window + 6 cross-sensor)."""
    base_row, flat_flags = extract_features_from_window(channel_arrays, sampling_rate_hz=sampling_rate_hz)
    extra_row: dict[str, float] = {}
    for ch in CHANNELS:
        ch_extra = extract_intra_window_extra(channel_arrays[ch], sampling_rate_hz=sampling_rate_hz)
        for k in INTRA_WINDOW_EXTRA_NAMES:
            extra_row[f"{ch}_{k}"] = ch_extra[k]
    cross_row = compute_cross_sensor_features(base_row)
    full_row = {**base_row, **extra_row, **cross_row}
    ordered = {k: float(full_row[k]) for k in SELF_CONTAINED_FEATURE_NAMES}
    return ordered, flat_flags


def add_causal_recording_temporal_features(
    df: pd.DataFrame,
    window_seconds: float,
    channels_for_lags: tuple[str, ...] = ("AN3", "AN8", "AN9"),
) -> pd.DataFrame:
    """Add strictly causal (backward-only) temporal, lag, and rolling features per recording_id."""
    out = df.copy()
    sort_cols = ["recording_id", "window_idx"] if "recording_id" in out.columns else ["window_idx"]
    out = out.sort_values(sort_cols).reset_index(drop=True)
    out["elapsed_sec"] = out["window_idx"].astype(np.float64) * float(window_seconds)

    group_key = out["recording_id"] if "recording_id" in out.columns else pd.Series(["upload"] * len(out))
    for ch in channels_for_lags:
        col = f"{ch}_rms"
        grp = out.groupby(group_key, sort=False)[col]
        # Backward-only lag-1 (at t=0, fallback to current value so rate-of-change is 0.0, zero future peeking)
        lag1 = grp.shift(1).fillna(out[col])
        out[f"{ch}_rms_lag1"] = lag1
        out[f"{ch}_rms_roc1"] = out[col] - lag1
        out[f"{ch}_rms_roll3_mean"] = grp.transform(lambda s: s.rolling(window=3, min_periods=1).mean())
        out[f"{ch}_rms_roll3_std"] = grp.transform(lambda s: s.rolling(window=3, min_periods=1).std(ddof=0)).fillna(0.0)
    return out
