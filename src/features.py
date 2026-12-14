"""Deterministic signal conditioning and feature extraction for NREL gearbox vibration data.

Shared identically by offline feature building, cross-validation, evaluation, and inference.
Follows reports/ML_IMPLEMENTATION_PLAN.md specifications strictly.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.signal.windows import hann
from scipy.stats import kurtosis, skew

CHANNELS: tuple[str, ...] = ("AN3", "AN4", "AN5", "AN6", "AN7", "AN8", "AN9", "AN10")
EXCLUDED_CHANNELS: tuple[str, ...] = ("Speed", "Torque")
SAMPLING_RATE_HZ: int = 40_000

WINDOW_CONFIGS: dict[str, int] = {
    "1s": 40_000,
    "2s": 80_000,
}

# Precision-limited flatline tolerance (8 ULPs at raw signal magnitude)
FLATLINE_ULP_FACTOR: float = 8.0

# Conservative IEEE-754 float64 normal-range underflow-prevention guards.
# Kept strictly above np.finfo(np.float64).tiny (~2.225e-308), distinct from subnormals (~4.94e-324).
POWER_FLOOR: float = 1e-300
AMP_FLOOR: float = 1e-150

TIME_FEATURE_NAMES: tuple[str, ...] = (
    "rms",
    "iqr",
    "peak_abs",
    "peak_to_peak",
    "crest_factor",
    "kurtosis_excess",
    "skewness",
    "shape_factor",
)

BAND_DEFINITIONS: tuple[tuple[str, float, float, bool], ...] = (
    ("band_10_100hz", 10.0, 100.0, False),
    ("band_100_500hz", 100.0, 500.0, False),
    ("band_500_2000hz", 500.0, 2000.0, False),
    ("band_2000_6000hz", 2000.0, 6000.0, False),
    ("band_6000_12000hz", 6000.0, 12000.0, False),
    ("band_12000_20000hz", 12000.0, 20000.0, True),
)

FREQ_FEATURE_NAMES: tuple[str, ...] = (
    "spectral_total_power",
    "dominant_freq_hz",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_entropy",
    "band_10_100hz",
    "band_100_500hz",
    "band_500_2000hz",
    "band_2000_6000hz",
    "band_6000_12000hz",
    "band_12000_20000hz",
)

PER_CHANNEL_FEATURE_NAMES: tuple[str, ...] = TIME_FEATURE_NAMES + FREQ_FEATURE_NAMES
FEATURE_NAMES: tuple[str, ...] = tuple(
    f"{ch}_{feat}" for ch in CHANNELS for feat in PER_CHANNEL_FEATURE_NAMES
)


@lru_cache(maxsize=8)
def _cached_hann_and_freqs(n: int, sampling_rate_hz: int) -> tuple[np.ndarray, float, np.ndarray]:
    """Return cached DFT-periodic Hann window, S2 energy sum, and rFFT frequency grid."""
    w = hann(n, sym=False).astype(np.float64)
    s2 = float(np.sum(w * w))
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sampling_rate_hz))
    return w, s2, freqs


def condition_window_channel(raw_signal: np.ndarray) -> tuple[np.ndarray, bool, float, float]:
    """Validate finiteness, detect precision-limited flatlines, and perform anchored DC centering.

    Order of operations:
      1. Validate finiteness on raw_signal.
      2. Evaluate raw dynamic range (ptp_raw) vs 8 * np.spacing(x_abs_max) BEFORE mean subtraction.
      3. Perform anchored DC centering: x_shifted = x - x[0]; x_c = x_shifted - mean(x_shifted).
      4. Check post-centering RMS against normal-range underflow guard AMP_FLOOR.

    Returns:
      (x_centered, is_flatline, rms, mean_abs)
    """
    arr = np.asarray(raw_signal, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("Window signal must contain at least one sample.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Window signal contains NaN or Inf values.")

    x_min = float(np.min(arr))
    x_max_val = float(np.max(arr))
    ptp_raw = x_max_val - x_min
    x_abs_max = max(abs(x_min), abs(x_max_val))
    ulp = float(np.spacing(x_abs_max)) if x_abs_max > 0.0 else 0.0
    is_precision_flatline = (ptp_raw == 0.0) or (ptp_raw <= FLATLINE_ULP_FACTOR * ulp)

    if is_precision_flatline:
        x_c = np.zeros_like(arr, dtype=np.float64)
        return x_c, True, 0.0, 0.0

    # Anchored subtraction removes DC offset prior to summation (Sterbenz's lemma)
    x_shifted = arr - arr[0]
    x_c = x_shifted - float(np.mean(x_shifted))
    rms = float(np.sqrt(np.mean(x_c * x_c)))
    mean_abs = float(np.mean(np.abs(x_c)))

    if rms <= AMP_FLOOR:
        return np.zeros_like(arr, dtype=np.float64), True, 0.0, 0.0

    return x_c, False, rms, mean_abs


def compute_single_sided_psd(
    x_centered: np.ndarray,
    sampling_rate_hz: int = SAMPLING_RATE_HZ,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute DFT-periodic Hann-windowed single-sided PSD and power-per-bin.

    DC (k=0) and Nyquist (k=N/2, even N) receive factor 1; interior bins receive factor 2.
    Returns (freqs, psd, p_bin, s2).
    """
    n = int(x_centered.size)
    w, s2, freqs = _cached_hann_and_freqs(n, int(sampling_rate_hz))
    spectrum = np.fft.rfft(x_centered * w)
    mag2 = (spectrum.real * spectrum.real) + (spectrum.imag * spectrum.imag)

    psd = mag2 / (float(sampling_rate_hz) * s2)
    p_bin = mag2 / (float(n) * s2)

    if n % 2 == 0:
        psd[1:-1] *= 2.0
        p_bin[1:-1] *= 2.0
    else:
        psd[1:] *= 2.0
        p_bin[1:] *= 2.0

    return freqs, psd, p_bin, s2


def extract_channel_features(
    raw_signal: np.ndarray,
    sampling_rate_hz: int = SAMPLING_RATE_HZ,
) -> tuple[dict[str, float], bool]:
    """Extract the 19 deterministic time- and frequency-domain features for one channel window."""
    x_c, is_flatline, rms, mean_abs = condition_window_channel(raw_signal)

    if is_flatline:
        zeros = {name: 0.0 for name in PER_CHANNEL_FEATURE_NAMES}
        return zeros, True

    # Time-domain features
    q75, q25 = np.percentile(x_c, [75.0, 25.0])
    iqr = float(q75 - q25)
    peak_abs = float(np.max(np.abs(x_c)))
    peak_to_peak = float(np.max(x_c) - np.min(x_c))
    crest_factor = float(peak_abs / rms) if rms > AMP_FLOOR else 0.0

    # Normalize by RMS prior to 3rd/4th moment calculation so low-amplitude signals
    # (e.g. 1e-80) never suffer x**4 underflow in float64.
    x_norm = x_c / rms
    kurt_val = float(kurtosis(x_norm, fisher=True, bias=False))
    skew_val = float(skew(x_norm, bias=False))
    if not np.isfinite(kurt_val):
        kurt_val = 0.0
    if not np.isfinite(skew_val):
        skew_val = 0.0

    shape_factor = float(rms / mean_abs) if mean_abs > AMP_FLOOR else 0.0

    # Frequency-domain features (exclude DC k=0, include up to Nyquist k=N/2)
    freqs, psd, p_bin, _ = compute_single_sided_psd(x_c, sampling_rate_hz=sampling_rate_hz)
    pos_freqs = freqs[1:]
    pos_psd = psd[1:]
    pos_p_bin = p_bin[1:]
    p_total = float(np.sum(pos_p_bin))

    if p_total <= POWER_FLOOR:
        spectral_feats = {name: 0.0 for name in FREQ_FEATURE_NAMES}
    else:
        dom_idx = int(np.argmax(pos_psd))
        dominant_freq_hz = float(pos_freqs[dom_idx])
        weights = pos_p_bin / p_total
        centroid_hz = float(np.sum(pos_freqs * weights))
        bandwidth_hz = float(np.sqrt(np.sum(((pos_freqs - centroid_hz) ** 2) * weights)))

        nz = weights > 0.0
        n_pos = weights.size
        entropy = (
            float(-np.sum(weights[nz] * np.log(weights[nz])) / np.log(float(n_pos)))
            if n_pos > 1
            else 0.0
        )

        spectral_feats = {
            "spectral_total_power": p_total,
            "dominant_freq_hz": dominant_freq_hz,
            "spectral_centroid_hz": centroid_hz,
            "spectral_bandwidth_hz": bandwidth_hz,
            "spectral_entropy": entropy,
        }
        for band_name, f_lo, f_hi, inclusive_hi in BAND_DEFINITIONS:
            if inclusive_hi:
                mask = (pos_freqs >= f_lo) & (pos_freqs <= f_hi)
            else:
                mask = (pos_freqs >= f_lo) & (pos_freqs < f_hi)
            spectral_feats[band_name] = float(np.sum(pos_p_bin[mask]) / p_total)

    features = {
        "rms": rms,
        "iqr": iqr,
        "peak_abs": peak_abs,
        "peak_to_peak": peak_to_peak,
        "crest_factor": crest_factor,
        "kurtosis_excess": kurt_val,
        "skewness": skew_val,
        "shape_factor": shape_factor,
        **spectral_feats,
    }
    return features, False


def extract_features_from_window(
    channel_arrays: Mapping[str, np.ndarray],
    sampling_rate_hz: int = SAMPLING_RATE_HZ,
) -> tuple[dict[str, float], dict[str, bool]]:
    """Extract all 152 features in canonical FEATURE_NAMES order for one 8-channel window."""
    missing = [ch for ch in CHANNELS if ch not in channel_arrays]
    if missing:
        raise ValueError(f"Missing required channels: {missing}")

    lengths = {ch: int(np.asarray(channel_arrays[ch]).ravel().size) for ch in CHANNELS}
    unique_lengths = set(lengths.values())
    if len(unique_lengths) != 1:
        raise ValueError(f"All channels in a window must have equal length; got {lengths}")

    row: dict[str, float] = {}
    flatline_flags: dict[str, bool] = {}
    for ch in CHANNELS:
        ch_feats, is_flat = extract_channel_features(
            channel_arrays[ch], sampling_rate_hz=sampling_rate_hz
        )
        flatline_flags[ch] = is_flat
        for feat_name in PER_CHANNEL_FEATURE_NAMES:
            row[f"{ch}_{feat_name}"] = ch_feats[feat_name]

    return row, flatline_flags


def segment_and_extract_recording(
    channel_arrays: Mapping[str, np.ndarray],
    window_samples: int,
    sampling_rate_hz: int = SAMPLING_RATE_HZ,
    recording_id: str | None = None,
    label: int | None = None,
    label_name: str | None = None,
) -> tuple[pd.DataFrame, list[dict[str, bool]], int]:
    """Segment 8-channel signals into non-overlapping windows and extract 152 features per window.

    Trailing samples fewer than window_samples are dropped (never zero-padded).
    Returns (features_df, per_window_flatline_flags, dropped_trailing_samples).
    """
    if window_samples <= 0:
        raise ValueError(f"window_samples must be positive, got {window_samples}")

    missing = [ch for ch in CHANNELS if ch not in channel_arrays]
    if missing:
        raise ValueError(f"Missing required channels: {missing}")

    arrays: dict[str, np.ndarray] = {}
    lengths: list[int] = []
    for ch in CHANNELS:
        arr = np.asarray(channel_arrays[ch], dtype=np.float64).ravel()
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Channel {ch} contains NaN or Inf values.")
        arrays[ch] = arr
        lengths.append(int(arr.size))

    if len(set(lengths)) != 1:
        raise ValueError(f"Channel length mismatch across AN3-AN10: {lengths}")

    total_samples = lengths[0]
    if total_samples < window_samples:
        raise ValueError(
            f"Signal has {total_samples} samples, fewer than required window_samples={window_samples}."
        )

    n_windows = total_samples // window_samples
    dropped_samples = total_samples - (n_windows * window_samples)

    rows: list[dict[str, object]] = []
    flatline_list: list[dict[str, bool]] = []
    for win_idx in range(n_windows):
        start = win_idx * window_samples
        end = start + window_samples
        win_slice = {ch: arrays[ch][start:end] for ch in CHANNELS}
        feat_row, flat_flags = extract_features_from_window(
            win_slice, sampling_rate_hz=sampling_rate_hz
        )
        flatline_list.append(flat_flags)

        meta: dict[str, object] = {}
        if recording_id is not None:
            meta["recording_id"] = recording_id
        meta["window_idx"] = win_idx
        meta["start_sample"] = start
        meta["end_sample"] = end
        if label is not None:
            meta["label"] = int(label)
        if label_name is not None:
            meta["label_name"] = label_name

        rows.append({**meta, **feat_row})

    df = pd.DataFrame(rows)
    meta_cols = [c for c in ["recording_id", "window_idx", "start_sample", "end_sample", "label", "label_name"] if c in df.columns]
    df = df[meta_cols + list(FEATURE_NAMES)]
    return df, flatline_list, dropped_samples


def validate_feature_matrix(df: pd.DataFrame, feature_names: Sequence[str] = FEATURE_NAMES) -> np.ndarray:
    """Assert exact column order and strict finiteness on extracted feature matrix."""
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing[:5]} (total {len(missing)})")
    x = df[list(feature_names)].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("Extracted feature matrix contains NaN or Inf values.")
    return x
