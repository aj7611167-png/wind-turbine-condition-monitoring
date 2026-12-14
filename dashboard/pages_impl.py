"""Page renderers for all 7 required pages of the Wind Turbine Condition Monitoring dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.data_loader import SAMPLES_DIR
from dashboard.styles import CHANNEL_INFO, PALETTE, apply_plotly_theme, render_kpi_card, render_page_header
from src.features import CHANNELS
from src.inference import run_prediction_pipeline

COLOR_MAP = {"Healthy": PALETTE["cyan"], "Damaged": PALETTE["red"]}


def render_overview(data: dict[str, Any], artifacts: dict[str, Any]) -> None:
    """Page 1: Dataset statistics, turbine/gearbox count, sensor count, data quality, and anomaly summary."""
    render_page_header(
        "Fleet & Gearbox Condition Overview",
        "NREL GRC Vibration Benchmark (738.zip) — 40 kHz Multi-Sensor Condition Monitoring",
    )

    clean = data["cleaning_summary"]
    meta = artifacts["metadata"]
    feat_1s = data["features_1s"]
    ch_sum = data["channel_summary"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Test Units & Recordings",
            "1 Turbine / 2 Gearboxes",
            f"{clean['n_recordings']} recordings ({clean['n_healthy_recordings']} Healthy, {clean['n_damaged_recordings']} Damaged)",
            PALETTE["cyan"],
        )
    with c2:
        render_kpi_card(
            "Vibration Sensors",
            f"{len(CHANNELS)} Channels",
            f"AN3–AN10 @ {clean['sampling_rate_hz']:,} Hz (60s each)",
            PALETTE["green"],
        )
    with c3:
        render_kpi_card(
            "Data Quality Audit",
            f"{clean['total_missing_nans']} NaN / {clean['total_infinite_values']} Inf",
            f"{clean['total_samples_all_8_channels']:,} samples • 0 duplicates",
            PALETTE["purple"],
        )
    with c4:
        test_m = meta["selected_model_heldout_test"]["window_metrics"]
        if_test = meta["iforest_heldout_test"]
        render_kpi_card(
            "Held-Out Anomaly Summary",
            f"{test_m['accuracy'] * 100:.1f}% ({meta['selected_model']})",
            f"Unsupervised IF AUC: {if_test['roc_auc']:.3f} | 1,200 1s windows",
            PALETTE["amber"],
        )

    st.info(
        "**Dataset Scope Note:** All 20 recordings (`H1`–`H10`, `D1`–`D10`) come from **one 750 kW test turbine** "
        "in the NREL dynamometer at a steady operating point (`22.09 rpm` main shaft, `1800 rpm` HSS, `50%` rated power) "
        "across **two physical gearboxes** (1 Healthy, 1 Damaged). No SCADA alarm log is included; instead, NREL teardown "
        "documented 7 concurrent damage modes on the Damaged unit."
    )

    col_left, col_right = st.columns([1.2, 1.0])
    with col_left:
        agg_rms = (
            ch_sum.groupby(["channel", "label_name"], as_index=False)["rms_ac"]
            .mean()
            .rename(columns={"rms_ac": "Mean AC RMS (m/s²)", "label_name": "Condition"})
        )
        fig = px.bar(
            agg_rms,
            x="channel",
            y="Mean AC RMS (m/s²)",
            color="Condition",
            barmode="group",
            color_discrete_map=COLOR_MAP,
            title="Mean DC-Centered Vibration RMS by Sensor (Healthy vs. Damaged Gearbox)",
        )
        st.plotly_chart(apply_plotly_theme(fig, height=390), use_container_width=True)

    with col_right:
        # Recording-level summary across H1-H10 & D1-D10
        rec_rms = (
            ch_sum.groupby(["recording_id", "label_name"], as_index=False)["rms_ac"]
            .mean()
            .rename(columns={"rms_ac": "Mean 8-Channel RMS (m/s²)", "label_name": "Condition"})
        )
        order = [f"H{i}" for i in range(1, 11)] + [f"D{i}" for i in range(1, 11)]
        rec_rms["recording_id"] = pd.Categorical(rec_rms["recording_id"], categories=order, ordered=True)
        rec_rms = rec_rms.sort_values("recording_id")
        fig2 = px.bar(
            rec_rms,
            x="recording_id",
            y="Mean 8-Channel RMS (m/s²)",
            color="Condition",
            color_discrete_map=COLOR_MAP,
            title="Fleet-Level Mean Vibration Amplitude Across All 20 Recordings",
        )
        st.plotly_chart(apply_plotly_theme(fig2, height=390), use_container_width=True)

    # Anomaly / condition summary table by recording
    st.subheader("Recording-Level Summary (20 × 60s Recordings, 1,200 Non-Overlapping 1s Windows)")
    rec_insp = data["recording_inspection"].copy()
    rec_insp["Split Assignment"] = np.where(
        rec_insp["recording_id"].isin(meta["test_recordings"]),
        "Held-Out Test (20%)",
        "Development CV (80%)",
    )
    st.dataframe(
        rec_insp[
            [
                "recording_id",
                "label_name",
                "Split Assignment",
                "sample_count",
                "duration_sec",
                "total_nans",
                "total_infs",
                "has_torque",
                "speed_mean",
                "file_size_mb",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )


def render_data_explorer(data: dict[str, Any]) -> None:
    """Page 2: Dataset preview, filters, recording selection, and interactive sensor trends."""
    render_page_header(
        "Interactive Data Explorer",
        "Filter Conditioned 1s Feature Windows & 100 Hz Vibration Envelopes Across AN3–AN10",
    )

    feat_1s = data["features_1s"]
    ts_df = data["cleaned_ts"]

    c1, c2, c3 = st.columns([1.0, 1.3, 1.3])
    with c1:
        cond_filter = st.selectbox("Condition Filter", ["All", "Healthy", "Damaged"])
    with c2:
        avail_recs = sorted(
            feat_1s[feat_1s["label_name"] == cond_filter]["recording_id"].unique().tolist()
            if cond_filter != "All"
            else feat_1s["recording_id"].unique().tolist()
        )
        selected_recs = st.multiselect("Select Recordings", avail_recs, default=avail_recs[:4])
    with c3:
        selected_channel = st.selectbox("Primary Sensor Channel", list(CHANNELS), index=6)

    if not selected_recs:
        st.warning("Please select at least one recording to explore.")
        return

    sub_feat = feat_1s[feat_1s["recording_id"].isin(selected_recs)].copy()
    sub_ts = ts_df[ts_df["recording_id"].isin(selected_recs)].copy()

    # 100 Hz envelope trend (stride down slightly if many recordings selected)
    st.subheader(f"100 Hz Conditioned RMS Envelope — {selected_channel} ({CHANNEL_INFO[selected_channel]})")
    plot_ts = sub_ts if len(selected_recs) <= 6 else sub_ts.iloc[::2]
    fig_ts = px.line(
        plot_ts,
        x="elapsed_sec",
        y=f"{selected_channel}_rms_10ms",
        color="recording_id",
        line_dash="label_name",
        labels={"elapsed_sec": "Elapsed Time (s)", f"{selected_channel}_rms_10ms": f"{selected_channel} 10ms RMS (m/s²)"},
        title=f"High-Resolution 10ms Block-RMS Vibration Trend ({selected_channel})",
    )
    st.plotly_chart(apply_plotly_theme(fig_ts, height=370), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        fig_box = px.box(
            sub_feat,
            x="recording_id",
            y=f"{selected_channel}_rms",
            color="label_name",
            color_discrete_map=COLOR_MAP,
            labels={f"{selected_channel}_rms": f"{selected_channel} 1s RMS (m/s²)", "recording_id": "Recording"},
            title=f"1s Window RMS Distribution ({selected_channel})",
        )
        st.plotly_chart(apply_plotly_theme(fig_box, height=360), use_container_width=True)

    with col_b:
        fig_scat = px.scatter(
            sub_feat,
            x=f"{selected_channel}_spectral_centroid_hz",
            y=f"{selected_channel}_rms",
            color="label_name",
            hover_data=["recording_id", "window_idx", f"{selected_channel}_kurtosis_excess"],
            color_discrete_map=COLOR_MAP,
            labels={
                f"{selected_channel}_spectral_centroid_hz": "Spectral Centroid (Hz)",
                f"{selected_channel}_rms": f"{selected_channel} 1s RMS (m/s²)",
            },
            title=f"Spectral Centroid vs. RMS Separation ({selected_channel})",
        )
        st.plotly_chart(apply_plotly_theme(fig_scat, height=360), use_container_width=True)

    st.subheader("Filtered Engineered Feature Table Preview (First 200 Rows)")
    preview_cols = [
        "recording_id",
        "label_name",
        "window_idx",
        "elapsed_sec",
        f"{selected_channel}_rms",
        f"{selected_channel}_peak_abs",
        f"{selected_channel}_kurtosis_excess",
        f"{selected_channel}_crest_factor",
        f"{selected_channel}_dominant_freq_hz",
        f"{selected_channel}_spectral_centroid_hz",
        "ratio_hss_to_lss_rms",
    ]
    st.dataframe(sub_feat[preview_cols].head(200), use_container_width=True, hide_index=True)


def render_data_cleaning(data: dict[str, Any]) -> None:
    """Page 3: Missing values, duplicates, excluded leakage channels, DC removal, and outlier audit."""
    render_page_header(
        "Data Cleaning & Integrity Audit",
        "Reproducible Conditioning Pipeline Results (Raw 738.zip & data/raw/ Preserved Untouched)",
    )

    clean = data["cleaning_summary"]
    outlier_df = data["outlier_audit"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Missing & Inf Values", f"{clean['total_missing_nans']} / {clean['total_infinite_values']}", "Across 384,000,000 samples", PALETTE["green"])
    with k2:
        render_kpi_card("Duplicate Files / Windows", f"{len(clean['duplicate_recordings'])} / {clean['duplicate_1s_windows']}", "Verified via SHA-256 hash", PALETTE["cyan"])
    with k3:
        render_kpi_card("Flatline Windows", f"{clean['total_flatline_channel_windows']}", "Out of 9,600 channel-windows", PALETTE["purple"])
    with k4:
        render_kpi_card(
            "1.5×IQR Physical Tail",
            f"{clean['mean_iqr_outlier_pct_by_class']['Damaged']:.2f}% (Dmg)",
            f"Healthy: {clean['mean_iqr_outlier_pct_by_class']['Healthy']:.2f}% — Retained",
            PALETTE["amber"],
        )

    st.warning(
        "**Leakage Channels Excluded:** `Speed` (mean `~0.092` in Healthy vs. `~1800 rpm` in Damaged) and `Torque` "
        "(100% absent in Healthy, `~150–152` in Damaged) were strictly removed so models learn only from the 8 shared vibration channels (`AN3`–`AN10`)."
    )

    col1, col2 = st.columns(2)
    with col1:
        dc_df = (
            outlier_df.groupby(["channel", "label_name"], as_index=False)["raw_dc_offset"]
            .mean()
            .rename(columns={"raw_dc_offset": "Mean Static DC Offset (m/s²)", "label_name": "Condition"})
        )
        fig_dc = px.bar(
            dc_df,
            x="channel",
            y="Mean Static DC Offset (m/s²)",
            color="Condition",
            barmode="group",
            color_discrete_map=COLOR_MAP,
            title="Raw Static DC Offset Removed via Anchored Centering",
        )
        st.plotly_chart(apply_plotly_theme(fig_dc, height=370), use_container_width=True)

    with col2:
        fig_out = px.box(
            outlier_df,
            x="channel",
            y="iqr_outlier_pct",
            color="label_name",
            color_discrete_map=COLOR_MAP,
            labels={"iqr_outlier_pct": "Samples Outside 1.5×IQR (%)", "label_name": "Condition"},
            title="Outlier Audit: Physical Vibration Tail Rate (Retained, Not Deleted)",
        )
        st.plotly_chart(apply_plotly_theme(fig_out, height=370), use_container_width=True)

    st.subheader("Excluded Metadata Channel Evidence (`Speed` & `Torque`)")
    excl_df = pd.DataFrame(clean["excluded_channel_audit"])
    st.dataframe(excl_df, use_container_width=True, hide_index=True)

    st.subheader("Per-Recording, Per-Channel Outlier & Conditioning Audit Table")
    st.dataframe(outlier_df, use_container_width=True, hide_index=True)


def render_turbine_monitoring(data: dict[str, Any], artifacts: dict[str, Any]) -> None:
    """Page 4: Individual gearbox/recording analysis, sensor profiles, and historical trends."""
    render_page_header(
        "Gearbox & Sensor Condition Monitoring",
        "Detailed Recording-Level Diagnostics Across All 8 Accelerometer Locations (AN3–AN10)",
    )

    ts_df = data["cleaned_ts"]
    win_df = data["cleaned_windows"]
    feat_1s = data["features_1s"]
    baseline = artifacts["metadata"]["healthy_baseline_stats"]

    c1, c2 = st.columns([1.2, 1.8])
    with c1:
        order = [f"H{i}" for i in range(1, 11)] + [f"D{i}" for i in range(1, 11)]
        rec_id = st.selectbox("Select Recording (H1–H10 Healthy | D1–D10 Damaged)", order, index=18)
    with c2:
        ch_select = st.multiselect(
            "Sensors to Plot (60s 100 Hz Trend)",
            list(CHANNELS),
            default=["AN3", "AN8", "AN9"],
        )

    rec_win = win_df[win_df["recording_id"] == rec_id].sort_values("window_idx")
    rec_feat = feat_1s[feat_1s["recording_id"] == rec_id].sort_values("window_idx")
    rec_ts = ts_df[ts_df["recording_id"] == rec_id].sort_values("elapsed_sec")
    cond = rec_win["label_name"].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Recording State", f"{rec_id} ({cond})", "NREL 750 kW Dynamometer", PALETTE["green"] if cond == "Healthy" else PALETTE["red"])
    with k2:
        render_kpi_card("AN9 (HS-SH Downwind)", f"{rec_win['AN9_rms'].mean():.2f} m/s²", f"Healthy base: {baseline['AN9']['rms']['mean']:.2f} m/s²", PALETTE["cyan"])
    with k3:
        render_kpi_card("AN8 (HS-SH Upwind)", f"{rec_win['AN8_rms'].mean():.2f} m/s²", f"Healthy base: {baseline['AN8']['rms']['mean']:.2f} m/s²", PALETTE["amber"])
    with k4:
        render_kpi_card("AN3 (Ring Gear 6h)", f"{rec_win['AN3_rms'].mean():.2f} m/s²", f"Healthy base: {baseline['AN3']['rms']['mean']:.2f} m/s²", PALETTE["purple"])

    if ch_select:
        melted = rec_ts.melt(
            id_vars=["elapsed_sec"],
            value_vars=[f"{ch}_rms_10ms" for ch in ch_select],
            var_name="Sensor",
            value_name="10ms RMS (m/s²)",
        )
        melted["Sensor"] = melted["Sensor"].str.replace("_rms_10ms", "", regex=False)
        fig_line = px.line(
            melted,
            x="elapsed_sec",
            y="10ms RMS (m/s²)",
            color="Sensor",
            title=f"{rec_id} ({cond}) — 60-Second Conditioned Vibration Trend (100 Hz Envelope)",
            labels={"elapsed_sec": "Elapsed Time (s)"},
        )
        st.plotly_chart(apply_plotly_theme(fig_line, height=360), use_container_width=True)

    col_l, col_r = st.columns(2)
    with col_l:
        # Healthy-baseline RMS Z-score across all 8 sensors for this recording
        z_rows = []
        for ch in CHANNELS:
            mu = baseline[ch]["rms"]["mean"]
            sd = baseline[ch]["rms"]["std"]
            val = float(rec_feat[f"{ch}_rms"].mean())
            z = (val - mu) / sd
            z_rows.append({"Channel": ch, "Location": CHANNEL_INFO[ch], "Mean RMS": round(val, 3), "Z-Score vs Healthy": round(z, 2)})
        z_df = pd.DataFrame(z_rows)
        fig_z = px.bar(
            z_df,
            x="Channel",
            y="Z-Score vs Healthy",
            color="Z-Score vs Healthy",
            color_continuous_scale="RdYlBu_r",
            hover_data=["Location", "Mean RMS"],
            title=f"{rec_id} — Sensor Deviation (σ) vs. Healthy Baseline (H1–H8)",
        )
        fig_z.add_hline(y=3.0, line_dash="dash", line_color=PALETTE["red"], annotation_text="+3σ Alert")
        fig_z.add_hline(y=-3.0, line_dash="dash", line_color=PALETTE["red"])
        st.plotly_chart(apply_plotly_theme(fig_z, height=360), use_container_width=True)

    with col_r:
        band_cols = [
            "band_10_100hz",
            "band_100_500hz",
            "band_500_2000hz",
            "band_2000_6000hz",
            "band_6000_12000hz",
            "band_12000_20000hz",
        ]
        band_rows = []
        for ch in CHANNELS:
            for b in band_cols:
                band_rows.append(
                    {
                        "Channel": ch,
                        "Frequency Band": b.replace("band_", "").replace("hz", " Hz"),
                        "Power Share": float(rec_feat[f"{ch}_{b}"].mean()),
                    }
                )
        band_df = pd.DataFrame(band_rows)
        fig_band = px.bar(
            band_df,
            x="Channel",
            y="Power Share",
            color="Frequency Band",
            title=f"{rec_id} — Mean Spectral Energy Distribution Across Bands",
        )
        st.plotly_chart(apply_plotly_theme(fig_band, height=360), use_container_width=True)

    st.subheader("Sensor Mounting Locations & Documented NREL Failure Modes")
    sensor_tbl = pd.DataFrame(
        [{"Channel": ch, "Mounting & Sensor Model": CHANNEL_INFO[ch]} for ch in CHANNELS]
    )
    st.dataframe(sensor_tbl, use_container_width=True, hide_index=True)


def render_anomaly_detection(artifacts: dict[str, Any]) -> None:
    """Page 5: Upload CSV or test held-out samples, run model, view anomaly scores & download results."""
    render_page_header(
        "Anomaly Detection & CSV Prediction Pipeline",
        "Upload Raw 8-Channel (AN3–AN10, 40 kHz) or Pre-Extracted Feature CSVs for Windowed Inference",
    )

    st.info(
        "**Interpretation Policy:** Predictions flag windows with elevated fault risk as **Potential Anomaly** "
        "(alongside unsupervised Isolation Forest scores and per-sensor Healthy-baseline z-score indicators). "
        "Potential anomalies are **screening indicators**—not confirmed mechanical failure diagnoses."
    )

    sample_files = {
        "Held-Out Healthy Sample (H9, 3s Raw 40 kHz)": SAMPLES_DIR / "sample_healthy_H9_3s_raw.csv",
        "Held-Out Damaged Sample (D9, 3s Raw 40 kHz)": SAMPLES_DIR / "sample_damaged_D9_3s_raw.csv",
        "Held-Out Mixed Features Sample (H10 + D10, 20 windows)": SAMPLES_DIR / "sample_heldout_H10_D10_features.csv",
    }

    mode = st.radio(
        "Input Source",
        ["Upload Custom CSV", "Load Held-Out Test Sample"],
        horizontal=True,
    )

    input_df: pd.DataFrame | None = None
    source_name = ""

    if mode == "Upload Custom CSV":
        uploaded = st.file_uploader("Choose a compatible CSV file (Raw AN3–AN10 or 222-Feature CSV)", type=["csv"])
        if uploaded is not None:
            try:
                input_df = pd.read_csv(uploaded)
                source_name = uploaded.name
            except Exception as exc:
                st.error(f"Failed to parse uploaded CSV: {exc}")
                return
    else:
        chosen = st.selectbox("Select Held-Out Sample Dataset (H9 / H10 / D9 / D10)", list(sample_files.keys()))
        sample_path = sample_files[chosen]
        if sample_path.exists():
            col_run, col_dl = st.columns([1.2, 1.0])
            with col_dl:
                st.download_button(
                    "Download Selected Sample CSV",
                    data=sample_path.read_bytes(),
                    file_name=sample_path.name,
                    mime="text/csv",
                )
            input_df = pd.read_csv(sample_path)
            source_name = sample_path.name
        else:
            st.error(f"Sample file not found: {sample_path}")
            return

    if input_df is None:
        st.caption("Upload a CSV file or switch to **Load Held-Out Test Sample** to run the prediction pipeline.")
        return

    try:
        with st.spinner(f"Validating schema and running prediction pipeline on `{source_name}`..."):
            results_df, summary = run_prediction_pipeline(input_df, artifacts=artifacts)
    except Exception as exc:
        st.error(f"Prediction Pipeline Validation Error: {exc}")
        return

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Windows Scored", f"{summary['n_windows_scored']}", f"Mode: {summary['input_mode']}", PALETTE["cyan"])
    with k2:
        render_kpi_card("Normal Readings", f"{summary['n_normal']}", f"Mean anomaly prob: {summary['mean_anomaly_probability']:.3f}", PALETTE["green"])
    with k3:
        render_kpi_card("Potential Anomalies", f"{summary['n_potential_anomalies']}", f"Anomaly rate: {summary['anomaly_rate_pct']:.1f}%", PALETTE["red"] if summary["n_potential_anomalies"] > 0 else PALETTE["green"])
    with k4:
        render_kpi_card("Dropped / Flatlines", f"{summary['dropped_trailing_samples']} / {len(summary['flatline_channels_detected'])}", f"Model: {summary['model_used']}", PALETTE["amber"])

    if summary["dropped_trailing_samples"] > 0:
        st.warning(f"Dropped {summary['dropped_trailing_samples']} trailing samples (< 1 full window of {summary['window_samples']:,} samples).")
    if summary["flatline_channels_detected"]:
        st.warning(f"Possible flatline / disconnected sensor detected on: {summary['flatline_channels_detected']}")

    st.subheader(f"Overall Assessment: {summary['overall_assessment']}")

    # Interactive Plotly anomaly score & probability chart
    fig_pred = go.Figure()
    fig_pred.add_trace(
        go.Scatter(
            x=results_df.index,
            y=results_df["anomaly_probability"],
            mode="lines+markers",
            name="Supervised Anomaly Probability",
            line=dict(color=PALETTE["cyan"], width=2),
            marker=dict(
                size=8,
                color=np.where(results_df["prediction_status"] == "Potential Anomaly", PALETTE["red"], PALETTE["green"]),
            ),
        )
    )
    fig_pred.add_trace(
        go.Scatter(
            x=results_df.index,
            y=results_df["iforest_anomaly_score"],
            mode="lines+markers",
            name="Isolation Forest Score (Unsup.)",
            line=dict(color=PALETTE["amber"], width=2, dash="dot"),
        )
    )
    fig_pred.add_hline(y=0.5, line_dash="dash", line_color=PALETTE["red"], annotation_text="Classifier Threshold (0.50)")
    fig_pred.update_layout(
        title="Per-Window Anomaly Probability & Unsupervised Isolation Forest Score",
        xaxis_title="Window Sequence Index",
        yaxis_title="Score / Probability",
    )
    st.plotly_chart(apply_plotly_theme(fig_pred, height=360), use_container_width=True)

    st.subheader("Per-Window Predictions & Sensor Warning Indicators")
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    st.download_button(
        "Download Prediction Results CSV",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name=f"predictions_{Path(source_name).stem}.csv",
        mime="text/csv",
        type="primary",
    )


def render_model_performance(data: dict[str, Any], artifacts: dict[str, Any]) -> None:
    """Page 6: Model metrics, comparisons, confusion matrix, ROC curves, and feature importance."""
    render_page_header(
        "Model Performance & Evaluation",
        "Strict Recording-Grouped 4-Fold Development CV & Single Held-Out Evaluation (H9, H10, D9, D10)",
    )

    cv_res = data["cv_results"]
    meta = artifacts["metadata"]
    sel_cfg = meta["selected_window_config"]
    sel_feat = meta["selected_feature_set"]
    sel_model = meta["selected_model"]

    if not cv_res.get("xgboost_available", True):
        st.warning(
            "**XGBoost Runtime Note:** `xgboost` could not be loaded on this macOS environment because OpenMP (`libomp.dylib`) "
            "is not installed (`brew not found`). Native scikit-learn `GradientBoosting` and `HistGradientBoosting` models were "
            "trained and benchmarked in its place alongside `RandomForest`, `ExtraTrees`, `SVM_RBF`, and `IsolationForest`."
        )

    sel_test = meta["selected_model_heldout_test"]["window_metrics"]
    sel_rec = meta["selected_model_heldout_test"]["recording_metrics"]["primary_mean_prob"]
    if_test = meta["iforest_heldout_test"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Selected Pipeline", f"{sel_model}", f"{sel_cfg} window • {meta['n_features']} features", PALETTE["cyan"])
    with k2:
        render_kpi_card("Held-Out Window F1", f"{sel_test['f1']*100:.2f}%", f"Acc: {sel_test['accuracy']*100:.2f}% | AUC: {sel_test['roc_auc']:.4f}", PALETTE["green"])
    with k3:
        render_kpi_card("Held-Out Recording Acc", f"{sel_rec['accuracy']*100:.1f}%", "4/4 recordings (H9, H10, D9, D10)", PALETTE["purple"])
    with k4:
        render_kpi_card("Unsupervised IF AUC", f"{if_test['roc_auc']:.4f}", f"F1@p95: {if_test['f1_at_p95']*100:.2f}% | Recall: {if_test['recall_at_p95']*100:.1f}%", PALETTE["amber"])

    # Build comparison table across all evaluated CV & Test runs
    st.subheader(f"Model Comparison ({sel_cfg} Window, {sel_feat})")
    rows = []
    for r in cv_res["cv_records"]:
        if r["window_config"] == sel_cfg and r["feature_set"] == sel_feat:
            m = r["model"]
            wm_cv = r["window_metrics"]
            wm_te = cv_res["heldout_test_results"][m]["window_metrics"]
            rows.append(
                {
                    "Model": m,
                    "Type": "Supervised",
                    "CV Accuracy": round(wm_cv["accuracy"], 4),
                    "CV F1": round(wm_cv["f1"], 4),
                    "CV ROC-AUC": round(wm_cv["roc_auc"], 4),
                    "Test Accuracy": round(wm_te["accuracy"], 4),
                    "Test Precision": round(wm_te["precision"], 4),
                    "Test Recall": round(wm_te["recall"], 4),
                    "Test F1": round(wm_te["f1"], 4),
                    "Test ROC-AUC": round(wm_te["roc_auc"], 4),
                }
            )
    if_cv = cv_res["iforest_cv_summary"][f"{sel_cfg}_{sel_feat}"]
    rows.append(
        {
            "Model": "IsolationForest (Healthy-Only)",
            "Type": "Unsupervised",
            "CV Accuracy": round(if_cv["accuracy_at_p95"], 4),
            "CV F1": round(if_cv["f1_at_p95"], 4),
            "CV ROC-AUC": round(if_cv["roc_auc"], 4),
            "Test Accuracy": round(if_test["accuracy_at_p95"], 4),
            "Test Precision": round(if_test["precision_at_p95"], 4),
            "Test Recall": round(if_test["recall_at_p95"], 4),
            "Test F1": round(if_test["f1_at_p95"], 4),
            "Test ROC-AUC": round(if_test["roc_auc"], 4),
        }
    )
    comp_df = pd.DataFrame(rows)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    col_cm, col_roc = st.columns(2)
    with col_cm:
        cm = sel_test["confusion_matrix"]
        cm_z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        fig_cm = px.imshow(
            cm_z,
            text_auto=True,
            x=["Predicted Healthy", "Predicted Damaged"],
            y=["True Healthy", "True Damaged"],
            color_continuous_scale="Blues",
            title=f"{sel_model} Held-Out Test Confusion Matrix (240 Windows)",
        )
        st.plotly_chart(apply_plotly_theme(fig_cm, height=360), use_container_width=True)

    with col_roc:
        roc_dict = cv_res["roc_curves_heldout_test"]
        fig_roc = go.Figure()
        for m_name, rdata in roc_dict.items():
            fig_roc.add_trace(
                go.Scatter(
                    x=rdata["fpr"],
                    y=rdata["tpr"],
                    mode="lines",
                    name=f"{m_name} (AUC={rdata['roc_auc']:.4f})",
                )
            )
        fig_roc.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#64748B"), name="Random Chance")
        )
        fig_roc.update_layout(
            title="Held-Out Test ROC Curves (H9, H10, D9, D10)",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
        )
        st.plotly_chart(apply_plotly_theme(fig_roc, height=360), use_container_width=True)

    # Feature importance
    st.subheader(f"Top 20 Feature Importances ({sel_model})")
    imp_df = pd.DataFrame(meta["selected_model_heldout_test"]["top_20_features"]).iloc[::-1]
    fig_imp = px.bar(
        imp_df,
        x="importance",
        y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale="Teal",
        title=f"Top 20 Most Informative Features — {sel_model}",
    )
    st.plotly_chart(apply_plotly_theme(fig_imp, height=500), use_container_width=True)

    with st.expander("View All 1s vs. 2s and Base-152 vs. Engineered-222 Development CV Runs"):
        all_rows = [
            {
                "Window": r["window_config"],
                "Feature Set": r["feature_set"],
                "Model": r["model"],
                "Win Acc": round(r["window_metrics"]["accuracy"], 4),
                "Win F1": round(r["window_metrics"]["f1"], 4),
                "Win AUC": round(r["window_metrics"]["roc_auc"], 4),
                "Rec Acc": round(r["recording_metrics"]["primary_mean_prob"]["accuracy"], 4),
                "CV Time (s)": r["cv_time_sec"],
            }
            for r in cv_res["cv_records"]
        ]
        st.dataframe(pd.DataFrame(all_rows), use_container_width=True, hide_index=True)


def render_about_project(artifacts: dict[str, Any]) -> None:
    """Page 7: Objectives, methodology, dataset details, technologies, and scientific limitations."""
    render_page_header(
        "About This Project",
        "Wind Turbine Fault Detection and Condition Monitoring Using Machine Learning",
    )

    st.markdown(
        """
        ### 1. Project Objectives
        - Inspect and audit real high-frequency (`40 kHz`) wind turbine gearbox accelerometer recordings (`738.zip`).
        - Build a reproducible, leakage-free data cleaning, EDA, and signal-processing feature engineering pipeline.
        - Train and evaluate supervised classifiers alongside an unsupervised Isolation Forest anomaly detector using strict recording-grouped validation.
        - Deliver an interactive industrial dashboard and CSV prediction system with per-sensor (`AN3`–`AN10`) warning indicators.

        ### 2. Dataset & DOE/NREL Acknowledgement
        - **Source:** U.S. Department of Energy (DOE) / National Renewable Energy Laboratory (NREL) Gearbox Reliability Collaborative (GRC) Vibration Condition Monitoring Benchmarking Datasets (`738.zip`).
        - **Structure:** `20` MATLAB `.mat` recordings (`H1.mat`–`H10.mat` Healthy, `D1.mat`–`D10.mat` Damaged), each `60.0 s` at `40,000 Hz` (`2,400,000` samples/channel).
        - **Sensors (`8` shared accelerometers, $\\text{m/s}^2$):** `AN3`–`AN4` (Ring gear), `AN5` (LS-SH), `AN6` (IMS-SH), `AN7`–`AN9` (HS-SH & bearings), `AN10` (Planet carrier).

        ### 3. Methodology Summary
        1. **Cleaning & Leakage Removal:** Excluded `Speed` (incompatible encoding across classes) and `Torque` (absent in Healthy), removed static DC offsets via anchored per-window subtraction, and verified zero NaNs/Infs/duplicates.
        2. **Feature Engineering (`222` self-contained features):** Extracted `152` time- and Hann-windowed PSD spectral-band features plus `64` intra-window rolling/min/max/rate-of-change features and `6` cross-sensor gearbox ratios.
        3. **Validation:** `16` development recordings (`H1`–`H8`, `D1`–`D8`) evaluated via 4-fold `StratifiedGroupKFold` (`groups=recording_id`) and tested once on `4` held-out recordings (`H9`, `H10`, `D9`, `D10`).

        ### 4. Technology Stack
        - **Data & Signal Processing:** Python 3.14, NumPy, SciPy, pandas, PyArrow
        - **Machine Learning:** scikit-learn (`RandomForest`, `ExtraTrees`, `SVC`, `GradientBoosting`, `HistGradientBoosting`, `IsolationForest`), joblib
        - **Visualization & UI:** Streamlit, Plotly, Matplotlib, Seaborn, pytest

        ### 5. Honest Limitations
        1. **Two Physical Gearboxes ($N = 2$):** `H1`–`H10` come from one healthy gearbox and `D1`–`D10` from one damaged gearbox; metrics prove discrimination between these two test units rather than fleet-wide generalization across unseen turbines.
        2. **Single Operating Condition:** All recordings were collected at `22.09 rpm` main shaft, `1800 rpm` nominal HSS, and `50%` rated power.
        3. **Binary Labels Only & No SCADA Alarms:** No per-sample fault-mode labels or SCADA alarm logs exist in `738.zip`; predictions flag `Potential Anomaly` rather than diagnosing one of the 7 teardown damage modes individually.
        """
    )
