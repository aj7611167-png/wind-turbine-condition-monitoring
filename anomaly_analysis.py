"""Page 4: Anomaly Analysis (IF vs PCA SPE + Operational & Weather Context) for WindGuard AI."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard.styles import PALETTE, render_historical_disclaimer, render_kpi_card, render_page_header


def render(fleet: pd.DataFrame, artifacts: dict) -> None:
    """Render the Anomaly Analysis page."""
    render_page_header(
        "WindGuard AI — Anomaly Analysis",
        "Isolation Forest vs. PCA SPE Comparison, Operational Context & Weather/WT03 Separation",
    )
    render_historical_disclaimer()

    c1, c2, c3 = st.columns([1.2, 1.2, 1.6])
    with c1:
        tid_filter = st.selectbox("Turbine Filter", ["All Turbines"] + sorted(fleet["turbine_id"].unique().tolist()))
    with c2:
        period_filter = st.selectbox("Period", ["Test Period (May–Jun 2020)", "Full Archive (Jan–Jun 2020)"])
    with c3:
        context_filter = st.selectbox(
            "Operational & Context Filter",
            [
                "All Flagged Anomalies (Both Models > p99.0)",
                "Physical-Fault Proxy Candidates (Excl. Weather & WT03 Crashes)",
                "Confirmed Healthy False-Alarm Candidates Only",
                "Weather & WT03 Comms Crash Windows Only",
            ],
        )

    sub = fleet if period_filter.startswith("Full") else fleet[fleet["split_period"] == period_filter]
    if tid_filter != "All Turbines":
        sub = sub[sub["turbine_id"] == tid_filter]

    both_anom = (sub["if_status"] == "Anomaly") & (sub["pca_status"] == "Anomaly")
    if_only = (sub["if_status"] == "Anomaly") & (sub["pca_status"] != "Anomaly")
    pca_only = (sub["if_status"] != "Anomaly") & (sub["pca_status"] == "Anomaly")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Agreement (Both > p99.5)", f"{int(both_anom.sum()):,}", "IF & PCA SPE both Anomaly", PALETTE["red"])
    with k2:
        render_kpi_card("IF-Only Anomalies", f"{int(if_only.sum()):,}", "IF > p99.5, PCA <= p99.5", PALETTE["cyan"])
    with k3:
        render_kpi_card("PCA-Only Anomalies", f"{int(pca_only.sum()):,}", "PCA > p99.5, IF <= p99.5", PALETTE["purple"])
    with k4:
        w_cnt = int(sub["in_weather_window"].sum())
        c_cnt = int(sub["in_wt03_crash_window"].sum())
        render_kpi_card("Separated Context Rows", f"{w_cnt + c_cnt:,}", f"Weather: {w_cnt:,} | WT03 Crash: {c_cnt:,}", PALETTE["amber"])

    st.subheader("Isolation Forest vs. PCA SPE (Sampled Historical Scatter)")
    # Stratified sample up to 3,500 points for crisp Altair scatter
    flagged = sub[(sub["if_status"] != "Normal") | (sub["pca_status"] != "Normal")]
    normal_bg = sub[(sub["if_status"] == "Normal") & (sub["pca_status"] == "Normal")]
    s_flag = flagged.sample(n=min(len(flagged), 2000), random_state=42) if len(flagged) > 0 else flagged
    s_norm = normal_bg.sample(n=min(len(normal_bg), 1500), random_state=42) if len(normal_bg) > 0 else normal_bg
    scat = pd.concat([s_norm, s_flag], ignore_index=True)

    scat["Context"] = np.where(
        scat["in_physical_alarm_window"],
        "Physical Fault Proxy Window",
        np.where(
            scat["in_weather_window"],
            "Weather Alarm (Separated)",
            np.where(
                scat["in_wt03_crash_window"],
                "WT03 Comms Crash (Separated)",
                np.where(scat["is_normal_baseline"], "Healthy Baseline", "Other Non-Normal"),
            ),
        ),
    )
    scat["log10_pca_spe"] = np.log10(np.maximum(scat["pca_spe"], 1e-6))

    scatter_chart = (
        alt.Chart(scat)
        .mark_circle(size=28, opacity=0.65)
        .encode(
            x=alt.X("if_score:Q", title="Isolation Forest Score"),
            y=alt.Y("log10_pca_spe:Q", title="log10(PCA SPE)"),
            color=alt.Color(
                "Context:N",
                scale=alt.Scale(
                    domain=[
                        "Healthy Baseline",
                        "Physical Fault Proxy Window",
                        "Weather Alarm (Separated)",
                        "WT03 Comms Crash (Separated)",
                        "Other Non-Normal",
                    ],
                    range=[PALETTE["green"], PALETTE["red"], PALETTE["amber"], PALETTE["purple"], PALETTE["muted"]],
                ),
            ),
            tooltip=[
                "turbine_id",
                "Timestamp:T",
                "Context",
                alt.Tooltip("if_score:Q", format=".4f"),
                alt.Tooltip("pca_spe:Q", format=".2f"),
                alt.Tooltip("Ambient WindSpeed Avg. [m/s]:Q", format=".1f"),
                alt.Tooltip("Grid Production Power Avg. [kW]:Q", format=".0f"),
            ],
        )
        .properties(height=360)
        .interactive()
    )
    st.altair_chart(scatter_chart, use_container_width=True)

    st.subheader("Flagged Timestamps & Operating Context Explorer")
    if context_filter == "Physical-Fault Proxy Candidates (Excl. Weather & WT03 Crashes)":
        tbl = sub[((sub["if_status"] == "Anomaly") | (sub["pca_status"] == "Anomaly")) & (~sub["in_weather_window"]) & (~sub["in_wt03_crash_window"])]
    elif context_filter == "Confirmed Healthy False-Alarm Candidates Only":
        tbl = sub[((sub["if_status"] == "Anomaly") | (sub["pca_status"] == "Anomaly")) & sub["is_normal_baseline"] & (~sub["in_physical_alarm_window"]) & (~sub["in_weather_window"]) & (~sub["in_wt03_crash_window"])]
    elif context_filter == "Weather & WT03 Comms Crash Windows Only":
        tbl = sub[sub["in_weather_window"] | sub["in_wt03_crash_window"]]
    else:
        tbl = sub[(sub["if_status"] != "Normal") | (sub["pca_status"] != "Normal")]

    tbl = tbl.sort_values("if_score", ascending=False).head(500)
    cols_show = [
        "turbine_id",
        "Timestamp",
        "if_score",
        "if_status",
        "if_sustained_30m",
        "pca_spe",
        "pca_status",
        "pca_sustained_30m",
        "is_normal_baseline",
        "Ambient WindSpeed Avg. [m/s]",
        "Grid Production Power Avg. [kW]",
        "Generator Bearing Temp. Avg. [°C]",
        "in_physical_alarm_window",
        "in_weather_window",
        "in_wt03_crash_window",
    ]
    st.caption(f"Showing top {len(tbl):,} flagged intervals (sorted by Isolation Forest score, max 500 displayed).")
    st.dataframe(tbl[cols_show], use_container_width=True, hide_index=True)
