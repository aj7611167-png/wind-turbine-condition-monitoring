"""Step 1: Inspect all 20 NREL gearbox vibration .mat recordings.

Verifies file presence, variable keys, array shapes, sampling duration,
missing/infinite values, per-channel statistics (AN3-AN10), and recording-level
stability across H1-H10 and D1-D10.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io
from scipy.stats import kurtosis, skew

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

SHARED_CHANNELS = ["AN3", "AN4", "AN5", "AN6", "AN7", "AN8", "AN9", "AN10"]
EXPECTED_SAMPLES = 2_400_000  # 60 seconds * 40,000 Hz
SAMPLING_RATE_HZ = 40_000


def inspect_all_recordings() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scan all .mat files in Healthy/ and Damaged/ and return summary tables."""
    file_rows = []
    channel_rows = []

    for label_name, label_val in [("Healthy", 0), ("Damaged", 1)]:
        folder = RAW_DIR / label_name
        mat_files = sorted(
            folder.glob("*.mat"),
            key=lambda p: (p.stem[0], int(p.stem[1:]) if p.stem[1:].isdigit() else 0),
        )
        if not mat_files:
            raise FileNotFoundError(f"No .mat files found in {folder}")

        for mat_path in mat_files:
            rec_id = mat_path.stem
            mat = scipy.io.loadmat(mat_path)
            keys = sorted(k for k in mat.keys() if not k.startswith("__"))
            missing_shared = [c for c in SHARED_CHANNELS if c not in keys]

            lengths = {k: int(mat[k].shape[0]) for k in keys if hasattr(mat[k], "shape")}
            shapes = {k: tuple(mat[k].shape) for k in keys if hasattr(mat[k], "shape")}

            total_nans = 0
            total_infs = 0
            for k in keys:
                arr = np.asarray(mat[k])
                total_nans += int(np.isnan(arr).sum())
                total_infs += int(np.isinf(arr).sum())

            speed_info = {}
            if "Speed" in mat:
                sp = np.asarray(mat["Speed"]).ravel()
                speed_info = {
                    "speed_min": float(np.min(sp)),
                    "speed_max": float(np.max(sp)),
                    "speed_mean": float(np.mean(sp)),
                }
            else:
                speed_info = {"speed_min": np.nan, "speed_max": np.nan, "speed_mean": np.nan}

            has_torque = "Torque" in mat
            torque_mean = float(np.mean(mat["Torque"])) if has_torque else np.nan

            file_rows.append(
                {
                    "recording_id": rec_id,
                    "label_name": label_name,
                    "label": label_val,
                    "file_size_mb": round(mat_path.stat().st_size / (1024**2), 2),
                    "keys": ",".join(keys),
                    "missing_shared_channels": ",".join(missing_shared) if missing_shared else "None",
                    "sample_count": lengths.get("AN3", -1),
                    "duration_sec": round(lengths.get("AN3", 0) / SAMPLING_RATE_HZ, 2),
                    "total_nans": total_nans,
                    "total_infs": total_infs,
                    "has_torque": has_torque,
                    "torque_mean": round(torque_mean, 3) if not np.isnan(torque_mean) else np.nan,
                    "speed_min": round(speed_info["speed_min"], 5),
                    "speed_max": round(speed_info["speed_max"], 5),
                    "speed_mean": round(speed_info["speed_mean"], 5),
                    "all_shapes_equal_2400000x1": all(v == (EXPECTED_SAMPLES, 1) for v in shapes.values()),
                }
            )

            for ch in SHARED_CHANNELS:
                if ch not in mat:
                    continue
                sig = np.asarray(mat[ch], dtype=np.float64).ravel()
                rms = float(np.sqrt(np.mean(sig**2)))
                sig_centered = sig - np.mean(sig)
                rms_ac = float(np.sqrt(np.mean(sig_centered**2)))
                # Check within-recording stationarity across six 10-second chunks
                chunks = sig_centered.reshape(6, 400_000)
                chunk_rms = np.sqrt(np.mean(chunks**2, axis=1))
                rms_cv_pct = float(np.std(chunk_rms) / np.mean(chunk_rms) * 100.0)

                channel_rows.append(
                    {
                        "recording_id": rec_id,
                        "label_name": label_name,
                        "label": label_val,
                        "channel": ch,
                        "mean_dc": float(np.mean(sig)),
                        "std": float(np.std(sig)),
                        "rms": rms,
                        "rms_ac": rms_ac,
                        "min": float(np.min(sig)),
                        "max": float(np.max(sig)),
                        "peak_abs": float(np.max(np.abs(sig_centered))),
                        "kurtosis_excess": float(kurtosis(sig_centered, fisher=True)),
                        "skewness": float(skew(sig_centered)),
                        "within_rec_10s_rms_cv_pct": rms_cv_pct,
                    }
                )

    files_df = pd.DataFrame(file_rows)
    channels_df = pd.DataFrame(channel_rows)
    return files_df, channels_df


def main() -> None:
    files_df, channels_df = inspect_all_recordings()
    files_df.to_csv(PROCESSED_DIR / "recording_inspection.csv", index=False)
    channels_df.to_csv(PROCESSED_DIR / "channel_summary.csv", index=False)

    print("=== FILE-LEVEL INSPECTION SUMMARY ===")
    print(
        files_df[
            [
                "recording_id",
                "label_name",
                "sample_count",
                "duration_sec",
                "total_nans",
                "total_infs",
                "has_torque",
                "speed_mean",
                "missing_shared_channels",
            ]
        ].to_string(index=False)
    )

    print("\n=== CHANNEL-LEVEL MEAN ACROSS RECORDINGS (Healthy vs Damaged) ===")
    agg = (
        channels_df.groupby(["label_name", "channel"])[
            ["rms_ac", "std", "peak_abs", "kurtosis_excess", "mean_dc", "within_rec_10s_rms_cv_pct"]
        ]
        .agg(["mean", "std"])
        .round(4)
    )
    print(agg.to_string())

    print("\n=== RECORDING-TO-RECORDING STABILITY (RMS_AC per recording) ===")
    pivot_rms = channels_df.pivot(index="recording_id", columns="channel", values="rms_ac")[SHARED_CHANNELS]
    # Sort H1..H10 then D1..D10
    order = [f"H{i}" for i in range(1, 11)] + [f"D{i}" for i in range(1, 11)]
    pivot_rms = pivot_rms.reindex([o for o in order if o in pivot_rms.index])
    print(pivot_rms.round(4).to_string())


if __name__ == "__main__":
    main()
