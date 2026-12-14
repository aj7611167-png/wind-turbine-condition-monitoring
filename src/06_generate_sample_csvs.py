"""Phase 6 Helper: Generate held-out test sample CSVs in data/samples/ for dashboard testing.

Strictly exports snippets from held-out test recordings (H9, H10, D9, D10) only—never
from development/training recordings (H1-H8, D1-D8).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import CHANNELS, SAMPLING_RATE_HZ

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)


def generate_samples() -> None:
    """Export 3-second raw held-out snippets (H9, D9) and mixed feature CSV (H10, D10)."""
    n_samples = 3 * SAMPLING_RATE_HZ  # 120,000 rows -> 3 non-overlapping 1s windows (~10 MB CSV)

    for rec_id, folder, out_name in [
        ("H9", "Healthy", "sample_healthy_H9_3s_raw.csv"),
        ("D9", "Damaged", "sample_damaged_D9_3s_raw.csv"),
    ]:
        mat = scipy.io.loadmat(RAW_DIR / folder / f"{rec_id}.mat")
        df_raw = pd.DataFrame({ch: np.asarray(mat[ch], dtype=np.float64).ravel()[:n_samples] for ch in CHANNELS})
        out_path = SAMPLES_DIR / out_name
        df_raw.to_csv(out_path, index=False)
        print(f"Saved {out_path.name}: shape={df_raw.shape} ({out_path.stat().st_size / (1024**2):.2f} MB)")

    # Mixed pre-extracted feature sample strictly from H10 & D10 (held-out test)
    feat_df = pd.read_csv(PROCESSED_DIR / "features_engineered_1s.csv")
    h10 = feat_df[feat_df["recording_id"] == "H10"].head(10)
    d10 = feat_df[feat_df["recording_id"] == "D10"].head(10)
    mixed = pd.concat([h10, d10], ignore_index=True).drop(columns=["label", "label_name"])
    mixed_path = SAMPLES_DIR / "sample_heldout_H10_D10_features.csv"
    mixed.to_csv(mixed_path, index=False)
    print(f"Saved {mixed_path.name}: shape={mixed.shape}")


if __name__ == "__main__":
    generate_samples()
