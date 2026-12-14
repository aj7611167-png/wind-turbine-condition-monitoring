"""Phase 4: Build extended zero-leakage feature datasets (1s and 2s windows).

Combines the 152 base features (src/features.py) with intra-window rolling/min/max/
rate-of-change features, cross-sensor ratios, and strictly causal within-recording
lag/rolling temporal features, saving to data/processed/features_engineered_{1s,2s}.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import CHANNELS, SAMPLING_RATE_HZ, WINDOW_CONFIGS
from src.feature_engineering import (
    SELF_CONTAINED_FEATURE_NAMES,
    add_causal_recording_temporal_features,
    extract_extended_features_from_window,
)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _iter_recordings() -> list[tuple[str, int, str, Path]]:
    items: list[tuple[str, int, str, Path]] = []
    for label_name, label_val in [("Healthy", 0), ("Damaged", 1)]:
        folder = RAW_DIR / label_name
        mat_files = sorted(
            folder.glob("*.mat"),
            key=lambda p: (p.stem[0], int(p.stem[1:]) if p.stem[1:].isdigit() else 0),
        )
        for p in mat_files:
            items.append((p.stem, label_val, label_name, p))
    return items


def build_engineered_datasets() -> dict[str, object]:
    """Generate 1s and 2s engineered feature datasets with zero future leakage."""
    recordings = _iter_recordings()
    loaded: list[tuple[str, int, str, dict[str, np.ndarray]]] = []
    for rec_id, label_val, label_name, mat_path in recordings:
        mat = scipy.io.loadmat(mat_path)
        ch_arrays = {ch: np.asarray(mat[ch], dtype=np.float64).ravel() for ch in CHANNELS}
        loaded.append((rec_id, label_val, label_name, ch_arrays))

    summary: dict[str, object] = {}
    for cfg_name, win_samples in WINDOW_CONFIGS.items():
        rows: list[dict[str, object]] = []
        for rec_id, label_val, label_name, ch_arrays in loaded:
            total_samples = ch_arrays[CHANNELS[0]].size
            n_windows = total_samples // win_samples
            for win_idx in range(n_windows):
                s0 = win_idx * win_samples
                s1 = s0 + win_samples
                win_slice = {ch: ch_arrays[ch][s0:s1] for ch in CHANNELS}
                feats, _ = extract_extended_features_from_window(win_slice, sampling_rate_hz=SAMPLING_RATE_HZ)
                rows.append(
                    {
                        "recording_id": rec_id,
                        "window_idx": win_idx,
                        "start_sample": s0,
                        "end_sample": s1,
                        "label": label_val,
                        "label_name": label_name,
                        **feats,
                    }
                )

        df = pd.DataFrame(rows)
        df = add_causal_recording_temporal_features(df, window_seconds=win_samples / SAMPLING_RATE_HZ)

        meta_cols = ["recording_id", "window_idx", "start_sample", "end_sample", "label", "label_name"]
        feat_cols = [c for c in df.columns if c not in meta_cols]
        assert np.all(np.isfinite(df[feat_cols].to_numpy(dtype=np.float64)))

        out_path = PROCESSED_DIR / f"features_engineered_{cfg_name}.csv"
        df.to_csv(out_path, index=False)
        summary[cfg_name] = {
            "output_file": str(out_path.relative_to(PROJECT_ROOT)),
            "n_rows": int(len(df)),
            "n_total_cols": int(df.shape[1]),
            "n_self_contained_features": len(SELF_CONTAINED_FEATURE_NAMES),
            "n_total_features": len(feat_cols),
        }
        print(f"[{cfg_name}] Saved {out_path.name}: shape={df.shape}, total_features={len(feat_cols)}")

    manifest = {
        "self_contained_feature_count": len(SELF_CONTAINED_FEATURE_NAMES),
        "self_contained_feature_names": list(SELF_CONTAINED_FEATURE_NAMES),
        "causal_temporal_features_added": [
            "elapsed_sec",
            "AN3_rms_lag1", "AN3_rms_roc1", "AN3_rms_roll3_mean", "AN3_rms_roll3_std",
            "AN8_rms_lag1", "AN8_rms_roc1", "AN8_rms_roll3_mean", "AN8_rms_roll3_std",
            "AN9_rms_lag1", "AN9_rms_roc1", "AN9_rms_roll3_mean", "AN9_rms_roll3_std",
        ],
        "datasets": summary,
    }
    (PROCESSED_DIR / "phase4_feature_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    build_engineered_datasets()
