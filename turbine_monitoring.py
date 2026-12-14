"""Page 2: Turbine Monitoring (WT01–WT10) for WindGuard AI."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard.styles import PALETTE, render_historical_disclaimer, render_kpi_card, render_page_header


SENSOR_GROUPS = {
    "Wind & Active Power": [
        "Ambient WindSpeed Avg. [m/s]",
        "Grid Production Power Avg. [kW]",
        "Grid Production PossiblePower Avg. [kW]",
    ],
    "Generator Temperatures": [
        "Generator Bearing Temp. Avg. [°C]",
        "Generator Bearing2 Temp. Avg. [°C]",
        "gen_phase_temp_mean [°C]",
        "Generator CoolingWater Temp. Avg. [°C]",
    ],
    "Gearbox & Hydraulics": [
        "Gear Oil TemperatureBasis Avg. [°C]",
        "gear_bearing_temp_max [°C]",
        "Hydraulic Oil Temp. Avg. [°C]",
        "Nacelle Temp. Avg. [°C]",
    ],
    "Pitch, Transformer & Grid": [
        "Blades PitchAngle Avg. [°]",
        "HVTrafo Phase1 Temp. Avg. [°C]",
        "Grid Busbar Temp. Avg. [°C]",
        "Grid Production Frequency Avg. [Hz]",
    ],
}


def render(fleet: pd.DataFrame, aw: pd.DataFrame, artifacts: dict) -> None:
    """Render the Turbine Monitoring page."""
    render_page_header(
        "WindGuard AI — Turbine Monitoring",
        "Historical 10-Minute Sensor Telemetry & Anomaly Score Trends (WT01–WT10)",
    )
    render_historical_disclaimer()

    turbines = sorted(fleet["turbine_id"].unique().tolist())
    c1, c2, c3 = st.columns([1.0, 1.6, 1.4])
    with c1:
        tid = st.selectbox("Select Turbine", turbines, index=0)
    with c2:
        min_dt = fleet["Timestamp"].min().date()
        max_dt = fleet["Timestamp"].max().date()
        date_range = st.date_input(
            "Historical Date Range (2020)",
            value=(pd.Timestamp("2020-05-01").date(), pd.Timestamp("2020-05-31").date()),
            min_value=min_dt,
            max_value=max_dt,
        )
    with c3:
        group_name = st.selectbox("Sensor Subsystem Group", list(SENSOR_GROUPS.keys()))

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        d_start, d_end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    else:
        d_start, d_end = pd.Timestamp(min_dt), pd.Timestamp(max_dt) + pd.Timedelta(days=1)

    tdf = fleet[(fleet["turbine_id"] == tid) & (fleet["Timestamp"] >= d_start) & (fleet["Timestamp"] <= d_end)].copy()
    if tdf.empty:
        st.warning("No historical SCADA records found in the selected date range.")
        return

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Wind Speed Avg", f"{tdf['Ambient WindSpeed Avg. [m/s]'].mean():.2f} m/s", f"Max {tdf['Ambient WindSpeed Max. [m/s]'].max():.1f} m/s", PALETTE["cyan"])
    with k2:
        render_kpi_card("Active Power Avg", f"{tdf['Grid Production Power Avg. [kW]'].mean():.0f} kW", f"Max {tdf['Grid Production Power Avg. [kW]'].max():.0f} kW", PALETTE["green"])
    with k3:
        render_kpi_card("Gen Bearing Temp", f"{tdf['Generator Bearing Temp. Avg. [°C]'].mean():.1f} °C", f"Max {tdf['Generator Bearing Temp. Avg. [°C]'].max():.0f} °C", PALETTE["amber"])
    with k4:
        render_kpi_card("Gear Oil Temp", f"{tdf['Gear Oil TemperatureBasis Avg. [°C]'].mean():.1f} °C", f"Max {tdf['Gear Oil TemperatureBasis Avg. [°C]'].max():.0f} °C", PALETTE["purple"])
    with k5:
        anom_cnt = int((tdf["if_status"] == "Anomaly").sum())
        render_kpi_card("IF Anomalies (>p99.5)", f"{anom_cnt:,}", f"Out of {len(tdf):,} intervals", PALETTE["red"])

    # Downsample to hourly mean only if > 3,000 points for smooth rendering
    sensors = SENSOR_GROUPS[group_name]
    plot_cols = sensors + ["if_score", "pca_spe"]
    if len(tdf) > 3000:
        plot_df = tdf.set_index("Timestamp")[plot_cols].resample("1h").mean().reset_index()
        st.caption(f"Displaying 1-hour averages across {len(tdf):,} 10-minute intervals for responsive charting.")
    else:
        plot_df = tdf[["Timestamp"] + plot_cols].copy()
        st.caption(f"Displaying full 10-minute resolution ({len(tdf):,} records).")

    st.subheader(f"{tid} — {group_name} Trends")
    sensor_melt = plot_df.melt(id_vars=["Timestamp"], value_vars=sensors, var_name="Sensor", value_name="Value")
    sensor_chart = (
        alt.Chart(sensor_melt)
        .mark_line(strokeWidth=1.6)
        .encode(
            x=alt.X("Timestamp:T", title="Historical Timestamp (2020)"),
            y=alt.Y("Value:Q", title="Sensor Reading"),
            color=alt.Color("Sensor:N"),
            tooltip=["Timestamp:T", "Sensor:N", alt.Tooltip("Value:Q", format=".2f")],
        )
        .properties(height=300)
        .interactive()
    )
    st.altair_chart(sensor_chart, use_container_width=True)

    st.subheader(f"{tid} — Anomaly Score Timeline (Calibrated p99.0 & p99.5 Thresholds)")
    if_thr = artifacts["config"]["chrono_thresholds"]["iforest"]
    pca_thr = artifacts["config"]["chrono_thresholds"]["pca_spe"]

    c_left, c_right = st.columns(2)
    with c_left:
        base_if = alt.Chart(plot_df).encode(x=alt.X("Timestamp:T", title="Timestamp"))
        line_if = base_if.mark_line(color=PALETTE["cyan"], strokeWidth=1.5).encode(
            y=alt.Y("if_score:Q", title="Isolation Forest Score"),
            tooltip=["Timestamp:T", alt.Tooltip("if_score:Q", format=".4f")],
        )
        rules_if = alt.Chart(pd.DataFrame([
            {"y": if_thr["p990"], "Label": "p99.0 Warning"},
            {"y": if_thr["p995"], "Label": "p99.5 Anomaly"},
        ])).mark_rule(strokeDash=[5, 4]).encode(
            y="y:Q",
            color=alt.Color("Label:N", scale=alt.Scale(domain=["p99.0 Warning", "p99.5 Anomaly"], range=[PALETTE["amber"], PALETTE["red"]])),
        )
        st.altair_chart((line_if + rules_if).properties(height=270, title="Isolation Forest Score"), use_container_width=True)

    with c_right:
        plot_df["log10_pca_spe"] = np.log10(np.maximum(plot_df["pca_spe"], 1e-6))
        base_pca = alt.Chart(plot_df).encode(x=alt.X("Timestamp:T", title="Timestamp"))
        line_pca = base_pca.mark_line(color=PALETTE["purple"], strokeWidth=1.5).encode(
            y=alt.Y("log10_pca_spe:Q", title="log10(PCA SPE)"),
            tooltip=["Timestamp:T", alt.Tooltip("pca_spe:Q", format=".2f")],
        )
        rules_pca = alt.Chart(pd.DataFrame([
            {"y": np.log10(pca_thr["p990"]), "Label": "p99.0 Warning"},
            {"y": np.log10(pca_thr["p995"]), "Label": "p99.5 Anomaly"},
        ])).mark_rule(strokeDash=[5, 4]).encode(
            y="y:Q",
            color=alt.Color("Label:N", scale=alt.Scale(domain=["p99.0 Warning", "p99.5 Anomaly"], range=[PALETTE["amber"], PALETTE["red"]])),
        )
        st.altair_chart((line_pca + rules_pca).properties(height=270, title="PCA SPE (log10 scale)"), use_container_width=True)

    st.subheader(f"{tid} — Logged Alarms & Warnings in Selected Window")
    aw_win = aw[(aw["turbine_id"] == tid) & (aw["detected_at"] >= d_start) & (aw["detected_at"] <= d_end)].sort_values("detected_at")
    if aw_win.empty:
        st.info("No Alarm or Warning log entries recorded for this turbine in the selected window.")
    else:
        st.dataframe(
            aw_win[["detected_at", "event_type", "category", "code", "severity", "description", "duration_sec"]],
            use_container_width=True,
            hide_index=True,
        )
