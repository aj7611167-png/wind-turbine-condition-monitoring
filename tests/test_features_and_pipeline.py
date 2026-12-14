"""Automated verification tests for Phase 1 signal conditioning and feature extraction.

Covers every requirement in Section 11 of reports/ML_IMPLEMENTATION_PLAN.md.
Uses deterministic synthetic signals only; never modifies 738.zip or raw data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    CHANNELS,
    FEATURE_NAMES,
    SAMPLING_RATE_HZ,
    compute_single_sided_psd,
    condition_window_channel,
    extract_channel_features,
    extract_features_from_window,
    segment_and_extract_recording,
)
from src.inference import extract_features_for_inference_raw_df


def _make_synthetic_window(
    n_samples: int = 40_000,
    freq_hz: float = 660.0,
    amplitude: float = 1.0,
    dc_offset: float = 0.0,
) -> dict[str, np.ndarray]:
    t = np.arange(n_samples, dtype=np.float64) / float(SAMPLING_RATE_HZ)
    out: dict[str, np.ndarray] = {}
    for idx, ch in enumerate(CHANNELS):
        phase = 0.15 * idx
        out[ch] = dc_offset + amplitude * np.sin(2.0 * np.pi * (freq_hz + 5.0 * idx) * t + phase)
    return out


@pytest.mark.parametrize("n_samples", [40_000, 80_000])
def test_exact_152_features_and_canonical_order(n_samples: int) -> None:
    """Feature extraction must output exactly 152 features in canonical FEATURE_NAMES order."""
    win = _make_synthetic_window(n_samples=n_samples)
    row, flat_flags = extract_features_from_window(win, sampling_rate_hz=SAMPLING_RATE_HZ)

    assert len(FEATURE_NAMES) == 152
    assert len(row) == 152
    assert list(row.keys()) == list(FEATURE_NAMES)
    assert all(not flag for flag in flat_flags.values())
    assert np.all(np.isfinite(list(row.values())))


def test_deterministic_repeated_extraction() -> None:
    """Identical raw signals must yield bit-for-bit identical features on repeated runs."""
    win = _make_synthetic_window(n_samples=40_000, freq_hz=172.5, amplitude=2.5, dc_offset=-1.2)
    row1, _ = extract_features_from_window(win)
    row2, _ = extract_features_from_window(win)

    vec1 = np.array([row1[k] for k in FEATURE_NAMES], dtype=np.float64)
    vec2 = np.array([row2[k] for k in FEATURE_NAMES], dtype=np.float64)
    assert np.array_equal(vec1, vec2)


@pytest.mark.parametrize("n_samples", [40_000, 80_000])
def test_psd_integration_parseval_consistency(n_samples: int) -> None:
    """Integrated single-sided PSD must match windowed time-domain mean-square power (Parseval)."""
    t = np.arange(n_samples, dtype=np.float64) / float(SAMPLING_RATE_HZ)
    nyquist_hz = SAMPLING_RATE_HZ / 2.0
    # Multi-tone signal including DC offset, interior tones, and Nyquist component
    sig = (
        4.25
        + 1.5 * np.sin(2.0 * np.pi * 30.0 * t)
        + 0.8 * np.cos(2.0 * np.pi * 660.0 * t)
        + 0.4 * np.cos(2.0 * np.pi * nyquist_hz * t)
    )
    x_c, is_flat, _, _ = condition_window_channel(sig)
    assert not is_flat

    freqs, psd, p_bin, s2 = compute_single_sided_psd(x_c, sampling_rate_hz=SAMPLING_RATE_HZ)
    df_hz = float(SAMPLING_RATE_HZ) / float(n_samples)

    from scipy.signal.windows import hann

    w = hann(n_samples, sym=False).astype(np.float64)
    expected_windowed_power = float(np.sum((w * x_c) ** 2) / s2)
    integrated_psd_power = float(np.sum(psd) * df_hz)
    summed_bin_power = float(np.sum(p_bin))

    assert np.isclose(integrated_psd_power, expected_windowed_power, rtol=1e-10, atol=0.0)
    assert np.isclose(summed_bin_power, expected_windowed_power, rtol=1e-10, atol=0.0)
    assert freqs[0] == 0.0
    assert freqs[-1] == nyquist_hz


@pytest.mark.parametrize("dc_offset", [0.0, 5.0, -42.5, 1e6])
def test_constant_signals_with_zero_and_nonzero_dc_offsets(dc_offset: float) -> None:
    """Constant signals with zero or nonzero DC offset trigger flatline and return finite zeros."""
    sig = np.full(40_000, dc_offset, dtype=np.float64)
    feats, is_flat = extract_channel_features(sig, sampling_rate_hz=SAMPLING_RATE_HZ)

    assert is_flat is True
    vals = np.array(list(feats.values()), dtype=np.float64)
    assert np.all(np.isfinite(vals))
    assert np.all(vals == 0.0)


def test_low_amplitude_valid_signal() -> None:
    """Valid low-amplitude signal (1e-8) must NOT be classified as flatline and must recover spectral peak."""
    n = 40_000
    t = np.arange(n, dtype=np.float64) / float(SAMPLING_RATE_HZ)
    amp = 1e-8
    sig = amp * np.sin(2.0 * np.pi * 660.0 * t)

    feats, is_flat = extract_channel_features(sig, sampling_rate_hz=SAMPLING_RATE_HZ)
    vals = np.array(list(feats.values()), dtype=np.float64)

    assert is_flat is False
    assert np.all(np.isfinite(vals))
    assert np.isclose(feats["rms"], amp / np.sqrt(2.0), rtol=1e-4)
    assert np.isclose(feats["dominant_freq_hz"], 660.0, atol=1.0)
    assert feats["band_500_2000hz"] > 0.99


def test_low_amplitude_valid_signal_with_substantial_dc_offset() -> None:
    """Valid 1e-8 oscillation on a substantial 1e4 DC offset (>1e4 ULPs) must stay valid and finite."""
    n = 40_000
    t = np.arange(n, dtype=np.float64) / float(SAMPLING_RATE_HZ)
    amp = 1e-8
    dc = 1e4
    sig = dc + amp * np.sin(2.0 * np.pi * 660.0 * t)

    # Confirm variation is representable in float64 well above 8 ULPs
    assert (np.max(sig) - np.min(sig)) > 8.0 * np.spacing(np.max(np.abs(sig)))

    feats, is_flat = extract_channel_features(sig, sampling_rate_hz=SAMPLING_RATE_HZ)
    vals = np.array(list(feats.values()), dtype=np.float64)

    assert is_flat is False
    assert np.all(np.isfinite(vals))
    assert np.isclose(feats["rms"], amp / np.sqrt(2.0), rtol=1e-4)
    assert np.isclose(feats["dominant_freq_hz"], 660.0, atol=1.0)
    assert feats["band_500_2000hz"] > 0.99


def test_training_and_inference_feature_parity() -> None:
    """Offline training feature pipeline and inference raw-CSV pipeline must produce identical features."""
    n_samples = 80_000  # 2 windows of 1s
    win_dict = _make_synthetic_window(n_samples=n_samples, freq_hz=300.0, amplitude=3.2, dc_offset=12.5)
    raw_df = pd.DataFrame(win_dict)

    train_df, train_flat, train_dropped = segment_and_extract_recording(
        channel_arrays=win_dict,
        window_samples=40_000,
        sampling_rate_hz=SAMPLING_RATE_HZ,
        recording_id="SYNTH1",
        label=0,
        label_name="Healthy",
    )
    inf_df, inf_flat, inf_info = extract_features_for_inference_raw_df(
        raw_df=raw_df,
        window_samples=40_000,
        sampling_rate_hz=SAMPLING_RATE_HZ,
    )

    assert train_dropped == 0
    assert inf_info["dropped_trailing_samples"] == 0
    assert train_flat == inf_flat
    assert list(inf_df.columns) == list(FEATURE_NAMES)

    x_train = train_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    x_inf = inf_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    assert np.array_equal(x_train, x_inf)


def test_malformed_inference_inputs_rejected() -> None:
    """Inference validator must reject missing channels, NaN/Inf, non-numeric, and short inputs."""
    valid = _make_synthetic_window(n_samples=40_000)

    # Missing channel
    df_missing = pd.DataFrame({k: v for k, v in valid.items() if k != "AN10"})
    with pytest.raises(ValueError, match="Missing required sensor channels"):
        extract_features_for_inference_raw_df(df_missing, window_samples=40_000)

    # NaN injection
    df_nan = pd.DataFrame(valid)
    df_nan.loc[100, "AN3"] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        extract_features_for_inference_raw_df(df_nan, window_samples=40_000)

    # Too few samples
    df_short = pd.DataFrame({k: v[:1000] for k, v in valid.items()})
    with pytest.raises(ValueError, match="fewer than required"):
        extract_features_for_inference_raw_df(df_short, window_samples=40_000)
