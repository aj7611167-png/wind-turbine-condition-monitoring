"""Main Streamlit entrypoint for Wind Turbine Condition Monitoring & Fault Detection.

Launch command:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.data_loader import get_model_artifacts, load_dashboard_data
from dashboard.pages_impl import (
    render_about_project,
    render_anomaly_detection,
    render_data_cleaning,
    render_data_explorer,
    render_model_performance,
    render_overview,
    render_turbine_monitoring,
)
from dashboard.styles import inject_industrial_css

st.set_page_config(
    page_title="Wind Turbine Condition Monitoring",
    page_icon="🌀",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_industrial_css()

PAGES = [
    "Overview",
    "Data Explorer",
    "Data Cleaning",
    "Turbine Monitoring",
    "Anomaly Detection",
    "Model Performance",
    "About Project",
]


def main() -> None:
    data = load_dashboard_data()
    artifacts = get_model_artifacts()

    with st.sidebar:
        st.title("Wind Turbine CM")
        st.caption("NREL GRC 40 kHz Vibration Benchmark")
        page = st.radio("Navigation", PAGES, index=0)
        st.divider()
        meta = artifacts["metadata"]
        st.markdown(
            f"**Active Model:** `{meta['selected_model']}`  \n"
            f"**Window:** `{meta['selected_window_config']}` (`{meta['window_samples']:,}` samples)  \n"
            f"**Features:** `{meta['n_features']}` self-contained  \n"
            f"**Held-Out Split:** `H9, H10, D9, D10`"
        )

    if page == "Overview":
        render_overview(data, artifacts)
    elif page == "Data Explorer":
        render_data_explorer(data)
    elif page == "Data Cleaning":
        render_data_cleaning(data)
    elif page == "Turbine Monitoring":
        render_turbine_monitoring(data, artifacts)
    elif page == "Anomaly Detection":
        render_anomaly_detection(artifacts)
    elif page == "Model Performance":
        render_model_performance(data, artifacts)
    elif page == "About Project":
        render_about_project(artifacts)


if __name__ == "__main__":
    main()
