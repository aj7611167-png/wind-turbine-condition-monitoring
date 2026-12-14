"""Page 5: Phase 3 Model Performance (Chronological vs. LOTO) for WindGuard AI."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

from src.dashboard.styles import PALETTE, render_historical_disclaimer, render_kpi_card, render_page_header


REPORTS_DIR = Path(__file__).resolve().parents[3] / "reports"


def render(reports: dict) -> None:
    """Render the Model Performance page."""
    render_page_header(
        "WindGuard AI — Phase 3 Model Performance",
        "Independent Evaluation of Chronological Future Prediction vs. Leave-One-Turbine-Out Generalization",
    )
    render_historical_disclaimer()

    metrics = reports["metrics"]
    exp1 = metrics["experiment_1_chronological"]
    exp2 = metrics["experiment_2_loto"]
    loto_df = reports["loto_df"]
    ep_df = reports["episodes_df"]

    st.warning(
        "**No Ground-Truth Maintenance Labels:** Conventional classification accuracy is intentionally omitted. "
        "Metrics below evaluate unsupervised models against **curated physical-fault proxy alarm episodes** "
        "(weather codes `144, 356, 509` and `WT03` comms crashes `98, 63, 97, 37` separated)."
    )

    # =========================================================================
    # EXPERIMENT 1: CHRONOLOGICAL
    # =========================================================================
    st.subheader("Experiment 1: Chronological Future Prediction (Train: Jan–Apr 2020 → Test: May–Jun 2020)")
    k1, k2, k3, k4 = st.columns(4)
    if_sust = exp1["models"]["iforest"]["operating_points"]["p990_sustained_30m"]
    pca_sust = exp1["models"]["pca_spe"]["operating_points"]["p990_sustained_30m"]

    with k1:
        render_kpi_card("Chrono Evaluable Episodes", f"{exp1['evaluable_episodes']} / 70", f"Excluded: {exp1['excluded_episodes']} | Test rows: {exp1['test_rows']:,}", PALETTE["cyan"])
    with k2:
        render_kpi_card("IF (p99.0 sust. 30m)", f"{if_sust['event_level_recall_total']*100:.1f}% Recall", f"Early (<t0): {if_sust['early_detection_recall']*100:.1f}% | FAR: {if_sust['false_alarm_rate_confirmed_healthy']*100:.2f}%", PALETTE["green"])
    with k3:
        render_kpi_card("PCA SPE (p99.0 sust. 30m)", f"{pca_sust['event_level_recall_total']*100:.1f}% Recall", f"Early (<t0): {pca_sust['early_detection_recall']*100:.1f}% | FAR: {pca_sust['false_alarm_rate_confirmed_healthy']*100:.2f}%", PALETTE["purple"])
    with k4:
        render_kpi_card("Median Early Lead Time", f"{if_sust['early_lead_time_hours_median']:.1f} h", f"PCA SPE: {pca_sust['early_lead_time_hours_median']:.1f} h (strictly < t0)", PALETTE["amber"])

    chrono_rows = []
    for model_key, label in [("iforest", "Isolation Forest"), ("pca_spe", "PCA SPE")]:
        for op_key, op in exp1["models"][model_key]["operating_points"].items():
            chrono_rows.append({
                "Model": label,
                "Operating Point": op_key,
                "Threshold": round(op["threshold"], 4),
                "Healthy FAR (%)": round(op["false_alarm_rate_confirmed_healthy"] * 100, 2),
                "Proxy Precision (%)": round(op["proxy_window_precision"] * 100, 1),
                "Proxy Recall (%)": round(op["proxy_window_recall"] * 100, 1),
                "Early Recall <t0 (%)": round(op["early_detection_recall"] * 100, 1),
                "Post-Onset Only (%)": round(op["post_onset_only_recall"] * 100, 1),
                "Total Event Recall (%)": round(op["event_level_recall_total"] * 100, 1),
                "Median Lead (h)": round(op["early_lead_time_hours_median"], 2),
                "Weather Trigger Rate (%)": round(op["weather_window_trigger_rate"] * 100, 1),
            })
    st.dataframe(pd.DataFrame(chrono_rows), use_container_width=True, hide_index=True)

    dist_img = REPORTS_DIR / "anomaly_score_distributions.png"
    if dist_img.exists():
        st.image(str(dist_img), caption="Chronological Test Set Anomaly Score Distributions Across Operational Strata", use_container_width=True)

    # =========================================================================
    # EXPERIMENT 2: LOTO
    # =========================================================================
    st.divider()
    st.subheader("Experiment 2: Leave-One-Turbine-Out (LOTO) — Cross-Turbine Generalization")
    st.info(
        "**Not Chronological Future Prediction:** Each LOTO fold trains on 9 turbines across Jan–Jun 2020 and evaluates "
        "on the 10th unseen turbine across Jan–Jun 2020 (`136` evaluable episodes, `2` excluded on `WT03` due to SCADA telemetry outages)."
    )

    if_loto = exp2["models"]["iforest"]["p990_sustained_30m"]
    pca_loto = exp2["models"]["pca_spe"]["p990_sustained_30m"]
    l1, l2, l3, l4 = st.columns(4)
    with l1:
        render_kpi_card("LOTO Evaluable Episodes", f"{exp2['total_evaluable_episodes']} / 138", f"Excluded: {exp2['total_excluded_episodes']} (WT03 outages)", PALETTE["cyan"])
    with l2:
        render_kpi_card("IF Mean LOTO FAR", f"{if_loto['mean_fold_far']*100:.2f}%", f"Pooled Event Recall: {if_loto['pooled_event_level_recall_total']*100:.1f}%", PALETTE["green"])
    with l3:
        render_kpi_card("PCA Mean LOTO FAR", f"{pca_loto['mean_fold_far']*100:.2f}%", f"WT01=13.61% (2000 kW setpoint shift)", PALETTE["red"])
    with l4:
        render_kpi_card("LOTO Median Lead Time", f"{if_loto['pooled_early_lead_time_hours_median']:.1f} h", f"PCA SPE: {pca_loto['pooled_early_lead_time_hours_median']:.1f} h", PALETTE["amber"])

    st.dataframe(loto_df, use_container_width=True, hide_index=True)

    loto_img = REPORTS_DIR / "loto_comparison.png"
    if loto_img.exists():
        st.image(str(loto_img), caption="LOTO Cross-Turbine Generalization: Event Recall and Healthy FAR by Held-Out Turbine", use_container_width=True)

    with st.expander("View Chronological Episode-Level Detections & Full Phase 3 Report"):
        st.dataframe(ep_df[ep_df["experiment"].str.startswith("Experiment_1")].head(140), use_container_width=True, hide_index=True)
        st.markdown(reports["report_md"])
