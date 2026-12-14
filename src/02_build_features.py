"""Phase 1: Build deterministic 1-second and 2-second non-overlapping window feature datasets.

Reads extracted .mat recordings from data/raw/{Healthy,Damaged}/ using only AN3-AN10
(strictly excluding Speed and Torque) and writes processed datasets + metadata summary
under data/processed/. Does NOT train any models.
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

from src.features import (
    CHANNELS,
    EXCLUDED_CHANNELS,
    FEATURE_NAMES,
    SAMPLING_RATE_HZ,
    WINDOW_CONFIGS,
    segment_and_extract_recording,
    validate_feature_matrix,
)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def iter_recordings() -> list[tuple[str, int, str, Path]]:
    """Return deterministically sorted list of (recording_id, label, label_name, mat_path)."""
    items: list[tuple[str, int, str, Path]] = []
    for label_name, label_val in [("Healthy", 0), ("Damaged", 1)]:
        folder = RAW_DIR / label_name
        mat_files = sorted(
            folder.glob("*.mat"),
            key=lambda p: (p.stem[0], int(p.stem[1:]) if p.stem[1:].isdigit() else 0),
        )
        if not mat_files:
            raise FileNotFoundError(f"No .mat files found in {folder}")
        for mat_path in mat_files:
            items.append((mat_path.stem, label_val, label_name, mat_path))
    return items


def build_feature_datasets() -> dict[str, dict[str, object]]:
    """Extract 1s and 2s non-overlapping feature matrices across all 20 recordings."""
    recordings = iter_recordings()
    validation_records: list[dict[str, object]] = []
    loaded_signals: list[tuple[str, int, str, dict[str, np.ndarray]]] = []

    for rec_id, label_val, label_name, mat_path in recordings:
        mat = scipy.io.loadmat(mat_path)
        keys = sorted(k for k in mat.keys() if not k.startswith("__"))
        missing_channels = [ch for ch in CHANNELS if ch not in keys]
        if missing_channels:
            raise KeyError(f"{rec_id} missing required vibration channels: {missing_channels}")

        dtypes = {ch: str(np.asarray(mat[ch]).dtype) for ch in CHANNELS}
        shapes = {ch: tuple(np.asarray(mat[ch]).shape) for ch in CHANNELS}

        ch_arrays: dict[str, np.ndarray] = {}
        for ch in CHANNELS:
            arr = np.asarray(mat[ch], dtype=np.float64).ravel()
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{rec_id}.{ch} contains NaN or Inf values.")
            ch_arrays[ch] = arr

        validation_records.append(
            {
                "recording_id": rec_id,
                "label": label_val,
                "label_name": label_name,
                "keys_present": keys,
                "excluded_present": [k for k in EXCLUDED_CHANNELS if k in keys],
                "dtypes": dtypes,
                "shapes": {k: list(v) for k, v in shapes.items()},
            }
        )
        loaded_signals.append((rec_id, label_val, label_name, ch_arrays))

    summary: dict[str, dict[str, object]] = {}
    for cfg_name, win_samples in WINDOW_CONFIGS.items():
        dfs: list[pd.DataFrame] = []
        total_flatlines = 0
        total_dropped = 0
        for rec_id, label_val, label_name, ch_arrays in loaded_signals:
            df_rec, flat_flags, dropped = segment_and_extract_recording(
                channel_arrays=ch_arrays,
                window_samples=win_samples,
                sampling_rate_hz=SAMPLING_RATE_HZ,
                recording_id=rec_id,
                label=label_val,
                label_name=label_name,
            )
            dfs.append(df_rec)
            total_dropped += dropped
            total_flatlines += sum(1 for wf in flat_flags if any(wf.values()))

        full_df = pd.concat(dfs, ignore_index=True)
        x = validate_feature_matrix(full_df, FEATURE_NAMES)
        assert x.shape[1] == len(FEATURE_NAMES) == 152

        out_path = PROCESSED_DIR / f"features_{cfg_name}.csv"
        full_df.to_csv(out_path, index=False)

        class_counts = full_df["label_name"].value_counts().to_dict()
        rec_counts = full_df.groupby("recording_id").size().to_dict()
        summary[cfg_name] = {
            "window_samples": win_samples,
            "window_seconds": win_samples / SAMPLING_RATE_HZ,
            "output_file": str(out_path.relative_to(PROJECT_ROOT)),
            "file_size_bytes": out_path.stat().st_size,
            "n_rows": int(full_df.shape[0]),
            "n_total_cols": int(full_df.shape[1]),
            "n_feature_cols": int(x.shape[1]),
            "n_recordings": int(full_df["recording_id"].nunique()),
            "class_distribution": {str(k): int(v) for k, v in class_counts.items()},
            "windows_per_recording": {str(k): int(v) for k, v in rec_counts.items()},
            "flatline_windows_detected": int(total_flatlines),
            "total_dropped_trailing_samples": int(total_dropped),
        }
        print(
            f"[{cfg_name}] Saved {out_path.name}: shape={full_df.shape}, "
            f"features={x.shape[1]}, classes={class_counts}, flatlines={total_flatlines}"
        )

    manifest = {
        "channels_included": list(CHANNELS),
        "channels_excluded": list(EXCLUDED_CHANNELS),
        "feature_count": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "sampling_rate_hz": SAMPLING_RATE_HZ,
        "recording_validation": validation_records,
        "datasets": summary,
    }
    manifest_path = PROCESSED_DIR / "phase1_feature_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved manifest: {manifest_path}")
    return summary


if __name__ == "__main__":
    build_feature_datasets()
