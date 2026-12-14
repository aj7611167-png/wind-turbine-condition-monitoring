"""Page 3: Simulated Live Prediction (CSV Upload & Manual Sensor Input) for WindGuard AI."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard.data_loader import PROCESSED_DIR
from src.dashboard.inference import (
    ENGINEERED_16_FEATURES,
    get_base_93_columns,
    prepare_106_feature_csv,
    prepare_and_score_manual_input,
    prepare_raw_or_cleaned_scada_csv,
    score_features_dataframe,
)
from src.dashboard.styles import PALETTE, render_kpi_card, render_page_header, render_simulation_disclaimer


def _make_sample_csvs(fleet: pd.DataFrame, features: list[str]) -> tuple[bytes, bytes]:
    """Build 5-row sample CSV templates from historical test rows for user testing."""
    sample_ml = fleet[fleet["split_period"] == "Test Period (May–Jun 2020)"].head(5)
    csv_106 = sample_ml[["turbine_id", "Timestamp"] + features].to_csv(index=False).encode("utf-8")

    # Build cleaned SCADA sample (base 93 columns)
    base_93 = get_base_93_columns(features)
    scada_path = PROCESSED_DIR / "scada_cleaned.parquet"
    try:
        sc = pd.read_parquet(scada_path, columns=["turbine_id", "Timestamp"] + base_93)
        sc_sub = sc[sc["Timestamp"] >= pd.Timestamp("2020-05-01")].head(5)
        csv_scada = sc_sub.to_csv(index=False).encode("utf-8")
    except Exception:
        csv_scada = csv_106
    return csv_scada, csv_106


def render(fleet: pd.DataFrame, artifacts: dict) -> None:
    """Render the Simulated Live Prediction page."""
    render_page_header(
        "WindGuard AI — Simulated Prediction Sandbox",
        "Score User-Provided SCADA CSVs or Manual Sensor Scenarios Using Saved Phase 3 Models",
    )
    render_simulation_disclaimer()

    config = artifacts["config"]
    features = config["selected_features"]
    baseline_mean = artifacts["scaler"].mean_
    if_thr = config["chrono_thresholds"]["iforest"]
    pca_thr = config["chrono_thresholds"]["pca_spe"]

    tab_csv, tab_manual = st.tabs(["CSV Upload Prediction", "Manual Sensor Input"])

    # =========================================================================
    # TAB 1: CSV UPLOAD
    # =========================================================================
    with tab_csv:
        st.markdown(
            "Upload either a **Raw / Cleaned SCADA CSV** (where WindGuard AI validates units, masks sentinels, "
            "and computes all 16 engineered features) or a **Pre-Engineered 106-Feature CSV**."
        )

        csv_scada_bytes, csv_106_bytes = _make_sample_csvs(fleet, features)
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download Sample Cleaned SCADA CSV (5 historical rows)",
                data=csv_scada_bytes,
                file_name="sample_scada_input.csv",
                mime="text/csv",
            )
        with d2:
            st.download_button(
                "Download Sample 106-Feature CSV (5 historical rows)",
                data=csv_106_bytes,
                file_name="sample_106_features_input.csv",
                mime="text/csv",
            )

        c_fmt, c_strict = st.columns([1.4, 1.2])
        with c_fmt:
            input_format = st.radio(
                "Uploaded CSV Format",
                ["Raw / Cleaned SCADA CSV", "Pre-Engineered 106-Feature CSV"],
                horizontal=True,
            )
        with c_strict:
            strict_mode = st.checkbox(
                "Strict Mode (block on any missing/NaN cell)",
                value=False,
                help="When unchecked, non-core auxiliary columns (<= 9) may be imputed from training baseline with explicit warnings.",
            )

        uploaded = st.file_uploader("Upload CSV file", type=["csv"])
        if uploaded is not None:
            try:
                raw_df = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"Could not parse uploaded CSV file: {exc}")
                return

            if input_format == "Pre-Engineered 106-Feature CSV":
                val_res = prepare_106_feature_csv(raw_df, features, baseline_mean, strict_mode=strict_mode)
            else:
                val_res = prepare_raw_or_cleaned_scada_csv(raw_df, features, baseline_mean, strict_mode=strict_mode)

            if not val_res.ok:
                st.error(val_res.error_message)
                if val_res.missing_columns:
                    with st.expander("View Missing Columns"):
                        st.write(val_res.missing_columns)
                return

            st.info(f"**Input Reliability Status:** {val_res.reliability_label} | **Sequential 10-min Timestamps:** {'Yes (30-min persistence active)' if val_res.is_sequential else 'No (30-min persistence NOT applied)'}")
            for w in val_res.warnings:
                st.warning(w)

            scored = score_features_dataframe(
                val_res.X_features,
                artifacts,
                timestamps=val_res.timestamps,
                apply_persistence=val_res.is_sequential,
            )
            if val_res.timestamps is not None:
                scored.insert(0, "Timestamp", val_res.timestamps.values)
            if "turbine_id" in raw_df.columns and len(raw_df) == len(scored):
                scored.insert(0, "turbine_id", raw_df["turbine_id"].values)

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Rows Scored", f"{len(scored):,}", "Simulated / User CSV", PALETTE["cyan"])
            with k2:
                render_kpi_card("IF Anomalies (>p99.5)", f"{int((scored['if_status']=='Anomaly').sum()):,}", f"Warnings: {int((scored['if_status']=='Warning').sum()):,}", PALETTE["amber"])
            with k3:
                render_kpi_card("PCA Anomalies (>p99.5)", f"{int((scored['pca_status']=='Anomaly').sum()):,}", f"Warnings: {int((scored['pca_status']=='Warning').sum()):,}", PALETTE["red"])
            with k4:
                render_kpi_card("Max IF / PCA Score", f"{scored['if_score'].max():.3f}", f"Max PCA SPE: {scored['pca_spe'].max():.1f}", PALETTE["purple"])

            st.dataframe(scored, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Predictions CSV",
                data=scored.to_csv(index=False).encode("utf-8"),
                file_name="windguard_simulated_predictions.csv",
                mime="text/csv",
            )

    # =========================================================================
    # TAB 2: MANUAL SENSOR INPUT
    # =========================================================================
    with tab_manual:
        st.warning(
            "**Partial Sensor Override Simulation:** You adjust 18 primary sensors below; the remaining "
            "88 auxiliary/engineered channels are either recomputed from your inputs or held at the "
            "training healthy-baseline mean (`scaler_chrono.mean_`). Isolated manual inputs do **not** apply 30-min persistence."
        )

        mean_map = dict(zip(features, baseline_mean))
        preset = st.selectbox(
            "Load Starting Parameter Preset",
            [
                "Training Healthy Baseline Mean",
                "Simulated Generator Bearing Overheat (88°C)",
                "Simulated Low Power / Pitch Fault at 11 m/s Wind",
            ],
        )

        defaults = {
            "Ambient WindSpeed Avg. [m/s]": round(float(mean_map["Ambient WindSpeed Avg. [m/s]"]), 2),
            "Ambient Temp. Avg. [°C]": round(float(mean_map["Ambient Temp. Avg. [°C]"]), 1),
            "Nacelle Temp. Avg. [°C]": round(float(mean_map["Nacelle Temp. Avg. [°C]"]), 1),
            "Generator RPM Avg. [RPM]": round(float(mean_map["Generator RPM Avg. [RPM]"]), 0),
            "Rotor RPM Avg. [RPM]": round(float(mean_map["Rotor RPM Avg. [RPM]"]), 1),
            "Grid Production Power Avg. [kW]": round(float(mean_map["Grid Production Power Avg. [kW]"]), 1),
            "Grid Production PossiblePower Avg. [kW]": round(float(mean_map["Grid Production PossiblePower Avg. [kW]"]), 1),
            "Blades PitchAngle Avg. [°]": round(float(mean_map["Blades PitchAngle Avg. [°]"]), 1),
            "Generator Bearing Temp. Avg. [°C]": round(float(mean_map["Generator Bearing Temp. Avg. [°C]"]), 1),
            "Generator Bearing2 Temp. Avg. [°C]": round(float(mean_map["Generator Bearing2 Temp. Avg. [°C]"]), 1),
            "Generator Phase1 Temp. Avg. [°C]": round(float(mean_map["Generator Phase1 Temp. Avg. [°C]"]), 1),
            "Generator Phase2 Temp. Avg. [°C]": round(float(mean_map["Generator Phase2 Temp. Avg. [°C]"]), 1),
            "Generator Phase3 Temp. Avg. [°C]": round(float(mean_map["Generator Phase3 Temp. Avg. [°C]"]), 1),
            "Gear Oil TemperatureBasis Avg. [°C]": round(float(mean_map["Gear Oil TemperatureBasis Avg. [°C]"]), 1),
            "Gear Bearing TemperatureHSRotorEnd Avg. [°C]": round(float(mean_map["Gear Bearing TemperatureHSRotorEnd Avg. [°C]"]), 1),
            "Hydraulic Oil Temp. Avg. [°C]": round(float(mean_map["Hydraulic Oil Temp. Avg. [°C]"]), 1),
            "HVTrafo Phase1 Temp. Avg. [°C]": round(float(mean_map["HVTrafo Phase1 Temp. Avg. [°C]"]), 1),
            "Grid Production Frequency Avg. [Hz]": round(float(mean_map["Grid Production Frequency Avg. [Hz]"]), 2),
        }

        if preset == "Simulated Generator Bearing Overheat (88°C)":
            defaults["Generator Bearing Temp. Avg. [°C]"] = 88.0
            defaults["Generator Bearing2 Temp. Avg. [°C]"] = 84.0
            defaults["Generator Phase1 Temp. Avg. [°C]"] = 92.0
        elif preset == "Simulated Low Power / Pitch Fault at 11 m/s Wind":
            defaults["Ambient WindSpeed Avg. [m/s]"] = 11.0
            defaults["Grid Production PossiblePower Avg. [kW]"] = 2200.0
            defaults["Grid Production Power Avg. [kW]"] = 450.0
            defaults["Blades PitchAngle Avg. [°]"] = 22.0

        with st.form("manual_sensor_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Wind, RPM & Pitch**")
                ws = st.number_input("Ambient WindSpeed Avg. [m/s]", 0.0, 40.0, defaults["Ambient WindSpeed Avg. [m/s]"], 0.5)
                amb_t = st.number_input("Ambient Temp. Avg. [°C]", -20.0, 50.0, defaults["Ambient Temp. Avg. [°C]"], 1.0)
                nac_t = st.number_input("Nacelle Temp. Avg. [°C]", 0.0, 70.0, defaults["Nacelle Temp. Avg. [°C]"], 1.0)
                gen_rpm = st.number_input("Generator RPM Avg. [RPM]", 0.0, 2200.0, defaults["Generator RPM Avg. [RPM]"], 25.0)
                rot_rpm = st.number_input("Rotor RPM Avg. [RPM]", 0.0, 25.0, defaults["Rotor RPM Avg. [RPM]"], 0.5)
                pitch = st.number_input("Blades PitchAngle Avg. [°]", -5.0, 95.0, defaults["Blades PitchAngle Avg. [°]"], 0.5)
            with c2:
                st.markdown("**Power & Grid**")
                pw = st.number_input("Grid Production Power Avg. [kW]", -100.0, 3500.0, defaults["Grid Production Power Avg. [kW]"], 50.0)
                poss_pw = st.number_input("Grid Production PossiblePower Avg. [kW]", 0.0, 3500.0, defaults["Grid Production PossiblePower Avg. [kW]"], 50.0)
                freq = st.number_input("Grid Production Frequency Avg. [Hz]", 0.0, 55.0, defaults["Grid Production Frequency Avg. [Hz]"], 0.05)
                hv1 = st.number_input("HVTrafo Phase1 Temp. Avg. [°C]", 0.0, 140.0, defaults["HVTrafo Phase1 Temp. Avg. [°C]"], 1.0)
                hyd_t = st.number_input("Hydraulic Oil Temp. Avg. [°C]", 0.0, 100.0, defaults["Hydraulic Oil Temp. Avg. [°C]"], 1.0)
                hour_day = st.slider("Hour of Day (for hour_sin/cos)", 0, 23, 12)
            with c3:
                st.markdown("**Generator & Gearbox Temps**")
                gb1 = st.number_input("Generator Bearing Temp. Avg. [°C]", 0.0, 145.0, defaults["Generator Bearing Temp. Avg. [°C]"], 1.0)
                gb2 = st.number_input("Generator Bearing2 Temp. Avg. [°C]", 0.0, 145.0, defaults["Generator Bearing2 Temp. Avg. [°C]"], 1.0)
                gp1 = st.number_input("Generator Phase1 Temp. Avg. [°C]", 0.0, 160.0, defaults["Generator Phase1 Temp. Avg. [°C]"], 1.0)
                gp2 = st.number_input("Generator Phase2 Temp. Avg. [°C]", 0.0, 160.0, defaults["Generator Phase2 Temp. Avg. [°C]"], 1.0)
                gp3 = st.number_input("Generator Phase3 Temp. Avg. [°C]", 0.0, 160.0, defaults["Generator Phase3 Temp. Avg. [°C]"], 1.0)
                goil = st.number_input("Gear Oil TemperatureBasis Avg. [°C]", 0.0, 110.0, defaults["Gear Oil TemperatureBasis Avg. [°C]"], 1.0)
                ghs = st.number_input("Gear Bearing HSRotorEnd Avg. [°C]", 0.0, 110.0, defaults["Gear Bearing TemperatureHSRotorEnd Avg. [°C]"], 1.0)

            submitted = st.form_submit_button("Run Simulated Prediction", type="primary")

        if submitted:
            overrides = {
                "Ambient WindSpeed Avg. [m/s]": ws,
                "Ambient Temp. Avg. [°C]": amb_t,
                "Nacelle Temp. Avg. [°C]": nac_t,
                "Generator RPM Avg. [RPM]": gen_rpm,
                "Rotor RPM Avg. [RPM]": rot_rpm,
                "Blades PitchAngle Avg. [°]": pitch,
                "Grid Production Power Avg. [kW]": pw,
                "Grid Production PossiblePower Avg. [kW]": poss_pw,
                "Grid Production Frequency Avg. [Hz]": freq,
                "HVTrafo Phase1 Temp. Avg. [°C]": hv1,
                "Hydraulic Oil Temp. Avg. [°C]": hyd_t,
                "Generator Bearing Temp. Avg. [°C]": gb1,
                "Generator Bearing2 Temp. Avg. [°C]": gb2,
                "Generator Phase1 Temp. Avg. [°C]": gp1,
                "Generator Phase2 Temp. Avg. [°C]": gp2,
                "Generator Phase3 Temp. Avg. [°C]": gp3,
                "Gear Oil TemperatureBasis Avg. [°C]": goil,
                "Gear Bearing TemperatureHSRotorEnd Avg. [°C]": ghs,
            }
            scored_row, dev_df, _ = prepare_and_score_manual_input(overrides, artifacts, hour_of_day=hour_day)
            r = scored_row.iloc[0]

            s1, s2, s3 = st.columns(3)
            with s1:
                acc_if = PALETTE["red"] if r["if_status"] == "Anomaly" else (PALETTE["amber"] if r["if_status"] == "Warning" else PALETTE["green"])
                render_kpi_card("Isolation Forest (Simulated)", f"{r['if_score']:.4f} ({r['if_status']})", f"p99.0={if_thr['p990']:.4f} | p99.5={if_thr['p995']:.4f}", acc_if)
            with s2:
                acc_pca = PALETTE["red"] if r["pca_status"] == "Anomaly" else (PALETTE["amber"] if r["pca_status"] == "Warning" else PALETTE["green"])
                render_kpi_card("PCA SPE (Simulated)", f"{r['pca_spe']:.2f} ({r['pca_status']})", f"p99.0={pca_thr['p990']:.2f} | p99.5={pca_thr['p995']:.2f}", acc_pca)
            with s3:
                render_kpi_card("30m Persistence", "N/A", "Not applicable to isolated manual inputs", PALETTE["muted"])

            st.subheader("Top 12 Standardized Sensor Deviations (|z| vs Training Baseline)")
            st.dataframe(dev_df, use_container_width=True, hide_index=True)
