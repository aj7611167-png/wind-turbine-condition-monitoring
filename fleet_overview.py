"""Page 1: Fleet Overview for WindGuard AI."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.dashboard.styles import PALETTE, render_historical_disclaimer, render_kpi_card, render_page_header


def render(fleet: pd.DataFrame, aw: pd.DataFrame, artifacts: dict) -> None:
    """Render the Fleet Overview page."""
    render_page_header(
        "WindGuard AI — Fleet Overview",
        "Historical 10-Turbine Fleet Health & Unsupervised Anomaly Summary (WT01–WT10)",
    )
    render_historical_disclaimer()

    c1, c2, c3 = st.columns([1.2, 1.4, 1.4])
    with c1:
        model_choice = st.selectbox("Primary Scoring Model", ["Isolation Forest", "PCA SPE"])
    with c2:
        period_choice = st.selectbox(
            "Historical Time Window",
            ["Test Period (May–Jun 2020)", "Full Archive (Jan–Jun 2020)"],
        )
    with c3:
        exclude_weather_wt03 = st.checkbox(
            "Exclude Weather & WT03 Comms Crash Windows",
            value=True,
            help="Separates weather cut-outs (144/356/509) and WT03 comms crashes (98/63/97/37) from physical anomaly counts.",
        )

    view_df = fleet if period_choice.startswith("Full") else fleet[fleet["split_period"] == period_choice]
    if exclude_weather_wt03:
        view_df = view_df[~view_df["in_weather_window"] & ~view_df["in_wt03_crash_window"]]

    status_col = "if_status" if model_choice == "Isolation Forest" else "pca_status"
    sust_col = "if_sustained_30m" if model_choice == "Isolation Forest" else "pca_sustained_30m"
    thr = artifacts["config"]["chrono_thresholds"]["iforest" if model_choice == "Isolation Forest" else "pca_spe"]

    total_rows = len(view_df)
    n_norm = int((view_df[status_col] == "Normal").sum())
    n_warn = int((view_df[status_col] == "Warning").sum())
    n_anom = int((view_df[status_col] == "Anomaly").sum())
    n_sust = int(view_df[sust_col].sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Turbines", "10", f"WT01–WT10 • {total_rows:,} intervals", PALETTE["cyan"])
    with k2:
        render_kpi_card("Normal Intervals", f"{n_norm:,}", f"{(n_norm / max(total_rows, 1)) * 100:.2f}% (<= p99.0)", PALETTE["green"])
    with k3:
        render_kpi_card("Warning Intervals", f"{n_warn:,}", f"{(n_warn / max(total_rows, 1)) * 100:.2f}% (p99.0–p99.5)", PALETTE["amber"])
    with k4:
        render_kpi_card("Anomaly Intervals", f"{n_anom:,}", f"{(n_anom / max(total_rows, 1)) * 100:.2f}% (> p99.5) • {n_sust:,} sust.", PALETTE["red"])

    st.caption(
        f"Active calibrated thresholds for **{model_choice}** (from Jan–Apr training healthy baseline): "
        f"`p99.0 = {thr['p990']:.4f}`, `p99.5 = {thr['p995']:.4f}`."
    )

    # Alarm proxy counts per turbine
    aw_sub = aw.copy()
    if not period_choice.startswith("Full"):
        aw_sub = aw_sub[aw_sub["detected_at"] >= pd.Timestamp(artifacts["config"]["chronological_cutoff"])]
    phys_counts = aw_sub[aw_sub["category"] == "physical_alarm"].groupby("turbine_id").size()
    weather_counts = aw_sub[aw_sub["category"] == "weather"].groupby("turbine_id").size()
    wt03_counts = aw_sub[aw_sub["category"] == "wt03_comm_crash"].groupby("turbine_id").size()

    rows = []
    for tid, grp in view_df.groupby("turbine_id"):
        n_t = len(grp)
        c_norm = int((grp[status_col] == "Normal").sum())
        c_warn = int((grp[status_col] == "Warning").sum())
        c_anom = int((grp[status_col] == "Anomaly").sum())
        c_sust = int(grp[sust_col].sum())
        anom_pct = (c_anom / max(n_t, 1)) * 100.0
        base_pct = float(grp["is_normal_baseline"].mean() * 100.0)
        if anom_pct >= 10.0:
            hist_status = "High Anomaly Rate"
        elif anom_pct >= 2.0 or c_warn / max(n_t, 1) >= 0.02:
            hist_status = "Elevated Watch"
        else:
            hist_status = "Nominal Archive"
        rows.append({
            "Turbine": tid,
            "Historical Status": hist_status,
            "Intervals": n_t,
            "Baseline Op (%)": round(base_pct, 1),
            "Normal": c_norm,
            "Warning": c_warn,
            "Anomaly": c_anom,
            "Anomaly (%)": round(anom_pct, 2),
            "30m Sustained": c_sust,
            "Physical Proxy Alarms": int(phys_counts.get(tid, 0)),
            "Weather / WT03 Crash Alarms (Sep.)": int(weather_counts.get(tid, 0) + wt03_counts.get(tid, 0)),
        })

    summary_df = pd.DataFrame(rows)

    st.subheader("Turbine-Wise Historical Status (Jan–Jun 2020)")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.subheader("Fleet Anomaly & Warning Distribution by Turbine")
    chart_melt = summary_df.melt(
        id_vars=["Turbine"],
        value_vars=["Warning", "Anomaly", "30m Sustained"],
        var_name="Category",
        value_name="Interval Count",
    )
    bar_chart = (
        alt.Chart(chart_melt)
        .mark_bar()
        .encode(
            x=alt.X("Turbine:N", title="Turbine"),
            y=alt.Y("Interval Count:Q", title="10-Min Intervals"),
            color=alt.Color(
                "Category:N",
                scale=alt.Scale(
                    domain=["Warning", "Anomaly", "30m Sustained"],
                    range=[PALETTE["amber"], PALETTE["red"], PALETTE["cyan"]],
                ),
            ),
            xOffset="Category:N",
            tooltip=["Turbine", "Category", "Interval Count"],
        )
        .properties(height=340)
    )
    st.altair_chart(bar_chart, use_container_width=True)
