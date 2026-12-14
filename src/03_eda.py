"""Phase 3: Exploratory Data Analysis (EDA) & figure generation.

Reads processed/cleaned artifacts and raw inspection tables to generate
publication-quality visualizations under reports/figures/ and quantitative
statistics in reports/eda_summary.json for reports/eda_report.md and the dashboard.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import CHANNELS

CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR = PROJECT_ROOT / "reports"

sns.set_theme(style="whitegrid", palette="deep")
PALETTE = {"Healthy": "#0EA5E9", "Damaged": "#EF4444"}

CHANNEL_LABELS = {
    "AN3": "AN3 (Ring Gear 6h)",
    "AN4": "AN4 (Ring Gear 12h)",
    "AN5": "AN5 (LS-SH Radial)",
    "AN6": "AN6 (IMS-SH Radial)",
    "AN7": "AN7 (HS-SH Radial)",
    "AN8": "AN8 (HS-SH Upwind Brg)",
    "AN9": "AN9 (HS-SH Downwind Brg)",
    "AN10": "AN10 (Carrier Downwind)",
}


def run_eda() -> dict[str, object]:
    """Generate all Phase 3 EDA visualizations and summary metrics."""
    rec_df = pd.read_csv(PROCESSED_DIR / "recording_inspection.csv")
    ch_df = pd.read_csv(PROCESSED_DIR / "channel_summary.csv")
    outlier_df = pd.read_csv(CLEANED_DIR / "outlier_audit.csv")
    feat_1s = pd.read_csv(PROCESSED_DIR / "features_1s.csv")
    win_1s = pd.read_parquet(CLEANED_DIR / "cleaned_windows_1s.parquet")

    # 1. Fault / Label Distribution (Recording-level & Window-level)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    rec_counts = rec_df["label_name"].value_counts().reindex(["Healthy", "Damaged"])
    win_counts = feat_1s["label_name"].value_counts().reindex(["Healthy", "Damaged"])

    axes[0].bar(rec_counts.index, rec_counts.values, color=[PALETTE["Healthy"], PALETTE["Damaged"]], width=0.5)
    axes[0].set_title("Recording-Level Class Distribution (20 Files, 2 Gearboxes)")
    axes[0].set_ylabel("Number of 60s Recordings")
    for i, v in enumerate(rec_counts.values):
        axes[0].text(i, v + 0.25, f"{v} ({v/20*100:.0f}%)", ha="center", fontweight="bold")
    axes[0].set_ylim(0, 12.5)

    axes[1].bar(win_counts.index, win_counts.values, color=[PALETTE["Healthy"], PALETTE["Damaged"]], width=0.5)
    axes[1].set_title("1-Second Non-Overlapping Window Distribution (1,200 Windows)")
    axes[1].set_ylabel("Number of 1s Windows")
    for i, v in enumerate(win_counts.values):
        axes[1].text(i, v + 15, f"{v} ({v/1200*100:.0f}%)", ha="center", fontweight="bold")
    axes[1].set_ylim(0, 720)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_class_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Channel Completeness & Leakage Audit Matrix
    avail_rows = []
    ordered_ids = [f"H{i}" for i in range(1, 11)] + [f"D{i}" for i in range(1, 11)]
    for _, row in rec_df.set_index("recording_id").reindex(ordered_ids).iterrows():
        keys = set(str(row["keys"]).split(","))
        rec_avail = {ch: (1.0 if ch in keys else 0.0) for ch in CHANNELS}
        rec_avail["Speed (Excluded)"] = 0.5 if row["label_name"] == "Healthy" and "Speed" in keys else (1.0 if "Speed" in keys else 0.0)
        rec_avail["Torque (Excluded)"] = 1.0 if bool(row["has_torque"]) else 0.0
        avail_rows.append(pd.Series(rec_avail, name=row.name))
    avail_mat = pd.DataFrame(avail_rows)

    fig, ax = plt.subplots(figsize=(11, 6))
    sns.heatmap(
        avail_mat,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        cbar_kws={"label": "1.0=Present & Consistent | 0.5=Format Mismatch | 0.0=Missing"},
        ax=ax,
    )
    ax.set_title("Channel Availability & Leakage Audit Across All 20 Recordings (0 NaN/Inf in AN3–AN10)")
    ax.set_ylabel("Recording ID")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_missing_and_channel_audit.png", dpi=150)
    plt.close(fig)

    # 3. Sensor Distributions (1s RMS across AN3-AN10, Healthy vs Damaged)
    rms_cols = [f"{ch}_rms" for ch in CHANNELS]
    rms_melt = feat_1s.melt(
        id_vars=["recording_id", "label_name"],
        value_vars=rms_cols,
        var_name="Channel",
        value_name="RMS (m/s^2)",
    )
    rms_melt["Channel"] = rms_melt["Channel"].str.replace("_rms", "", regex=False)

    fig, ax = plt.subplots(figsize=(12, 5.5))
    sns.boxplot(
        data=rms_melt,
        x="Channel",
        y="RMS (m/s^2)",
        hue="label_name",
        palette=PALETTE,
        showfliers=True,
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.4},
        ax=ax,
    )
    ax.set_title("DC-Centered 1s Vibration RMS Distribution by Sensor (Healthy vs. Damaged Gearbox)")
    ax.set_ylabel("RMS Acceleration (m/s²)")
    ax.set_xlabel("Accelerometer Channel")
    ax.legend(title="Gearbox State")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_sensor_rms_distributions.png", dpi=150)
    plt.close(fig)

    # 4. Correlation Heatmaps (Healthy vs Damaged inter-channel RMS correlation)
    h_corr = feat_1s[feat_1s["label"] == 0][rms_cols].rename(columns=lambda c: c.replace("_rms", "")).corr()
    d_corr = feat_1s[feat_1s["label"] == 1][rms_cols].rename(columns=lambda c: c.replace("_rms", "")).corr()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.heatmap(h_corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[0])
    axes[0].set_title("Healthy Gearbox: Inter-Sensor 1s RMS Correlation")
    sns.heatmap(d_corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[1])
    axes[1].set_title("Damaged Gearbox: Inter-Sensor 1s RMS Correlation")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_correlation_heatmaps.png", dpi=150)
    plt.close(fig)

    # 5. Time-Series Trends: Recording-to-Recording Drift & Within-Recording 60s Trace
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    ch_piv = ch_df.pivot(index="recording_id", columns="channel", values="rms_ac")
    h_order = [f"H{i}" for i in range(1, 11)]
    d_order = [f"D{i}" for i in range(1, 11)]
    for ch in ["AN3", "AN6", "AN8", "AN9"]:
        axes[0].plot(range(1, 11), ch_piv.loc[h_order, ch], marker="o", linestyle="--", label=f"{ch} Healthy")
        axes[0].plot(range(1, 11), ch_piv.loc[d_order, ch], marker="s", linestyle="-", label=f"{ch} Damaged")
    axes[0].set_title("Recording-to-Recording RMS Drift (H1–H10 vs. D1–D10)")
    axes[0].set_xlabel("Recording Sequence Index (1 to 10)")
    axes[0].set_ylabel("AC RMS (m/s²)")
    axes[0].set_xticks(range(1, 11))
    axes[0].legend(ncol=2, fontsize=8)

    # Within-recording 60s 1s-window trace for H1 vs D1 vs D10 on AN8 & AN9
    for rec, ls, col in [("H1", "--", "#0EA5E9"), ("D1", "-", "#F59E0B"), ("D10", "-", "#EF4444")]:
        sub = win_1s[win_1s["recording_id"] == rec].sort_values("window_idx")
        axes[1].plot(sub["start_sec"], sub["AN8_rms"], linestyle=ls, color=col, label=f"{rec} AN8")
        axes[1].plot(sub["start_sec"], sub["AN9_rms"], linestyle=":", color=col, label=f"{rec} AN9")
    axes[1].set_title("Within-Recording 1s RMS Stability (H1 vs. D1 vs. D10 on HS-SH Bearings)")
    axes[1].set_xlabel("Elapsed Time Within 60s Recording (s)")
    axes[1].set_ylabel("1s RMS Acceleration (m/s²)")
    axes[1].legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_timeseries_trends.png", dpi=150)
    plt.close(fig)

    # 6. Unit-Wise & Recording-Wise Heatmap Comparison
    rec_rms = ch_df.pivot(index="recording_id", columns="channel", values="rms_ac").reindex(ordered_ids)[list(CHANNELS)]
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    sns.heatmap(rec_rms, annot=True, fmt=".2f", cmap="magma", ax=ax)
    ax.set_title("Recording-Wise AC RMS Across All 20 Files (H1–H10 vs. D1–D10)")
    ax.set_ylabel("Recording ID")
    ax.set_xlabel("Vibration Sensor")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_recording_wise_comparison.png", dpi=150)
    plt.close(fig)

    # 7. Outlier & Tail Analysis (IQR Outlier % and Max |z| across channels)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    sns.barplot(
        data=outlier_df,
        x="channel",
        y="iqr_outlier_pct",
        hue="label_name",
        palette=PALETTE,
        errorbar="sd",
        ax=axes[0],
    )
    axes[0].set_title("1.5×IQR Tail Rate (%) Across 48M Samples per Channel")
    axes[0].set_ylabel("Samples Outside 1.5×IQR (%)")
    axes[0].set_xlabel("Sensor Channel")

    sns.barplot(
        data=outlier_df,
        x="channel",
        y="max_abs_z",
        hue="label_name",
        palette=PALETTE,
        errorbar="sd",
        ax=axes[1],
    )
    axes[1].set_title("Peak Standardized Amplitude (Max |z|) per Channel")
    axes[1].set_ylabel("Max |x_c| / σ")
    axes[1].set_xlabel("Sensor Channel")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_outlier_analysis.png", dpi=150)
    plt.close(fig)

    # 8. Spectral Band Power Comparison (Damaged vs Healthy mean band shares)
    band_cols = [
        "band_10_100hz",
        "band_100_500hz",
        "band_500_2000hz",
        "band_2000_6000hz",
        "band_6000_12000hz",
        "band_12000_20000hz",
    ]
    # Focus on AN8 and AN9 (HS-SH bearings) and AN3 (Ring gear)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, ch in zip(axes, ["AN3", "AN8", "AN9"]):
        cols = [f"{ch}_{b}" for b in band_cols]
        sub_b = feat_1s.groupby("label_name")[cols].mean().T
        sub_b.index = [b.replace("band_", "").replace("hz", " Hz") for b in band_cols]
        sub_b[["Healthy", "Damaged"]].plot(
            kind="bar",
            color=[PALETTE["Healthy"], PALETTE["Damaged"]],
            ax=ax,
            rot=30,
        )
        ax.set_title(f"{CHANNEL_LABELS[ch]} Band Energy")
        ax.set_ylabel("Relative Spectral Power Share")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "08_spectral_band_comparison.png", dpi=150)
    plt.close(fig)

    # Compute top discriminating features (absolute correlation with binary label)
    feature_cols = [c for c in feat_1s.columns if c not in {"recording_id", "window_idx", "start_sample", "end_sample", "label", "label_name"}]
    corrs = feat_1s[feature_cols].apply(lambda s: s.corr(feat_1s["label"])).dropna()
    top_pos = corrs.sort_values(ascending=False).head(10).round(4).to_dict()
    top_neg = corrs.sort_values(ascending=True).head(10).round(4).to_dict()

    # Channel RMS ratio Damaged / Healthy
    ch_means = ch_df.groupby(["label_name", "channel"])["rms_ac"].mean().unstack(0)
    ch_means["damaged_to_healthy_ratio"] = (ch_means["Damaged"] / ch_means["Healthy"]).round(3)

    eda_summary = {
        "n_recordings": int(len(rec_df)),
        "n_windows_1s": int(len(feat_1s)),
        "channel_rms_ac_comparison": {
            ch: {
                "healthy_mean_rms": round(float(ch_means.loc[ch, "Healthy"]), 4),
                "damaged_mean_rms": round(float(ch_means.loc[ch, "Damaged"]), 4),
                "ratio_damaged_to_healthy": float(ch_means.loc[ch, "damaged_to_healthy_ratio"]),
            }
            for ch in CHANNELS
        },
        "top_positively_correlated_features_with_damaged": top_pos,
        "top_negatively_correlated_features_with_damaged": top_neg,
        "alarm_information_status": (
            "No SCADA alarm log is present in 738.zip. Instead, NREL PDF Table 5 documents "
            "7 physical post-disassembly damage modes on the single damaged gearbox."
        ),
        "figures_generated": sorted(p.name for p in FIGURES_DIR.glob("*.png")),
    }
    (REPORTS_DIR / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")
    print("Phase 3 EDA complete. Generated", len(eda_summary["figures_generated"]), "figures.")
    return eda_summary


if __name__ == "__main__":
    run_eda()
