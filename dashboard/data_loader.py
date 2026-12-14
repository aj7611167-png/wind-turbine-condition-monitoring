"""Cached artifact and dataset loaders for the Wind Turbine Condition Monitoring dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import load_model_artifacts

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CLEANED_DIR = PROJECT_ROOT / "data" / "cleaned"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> dict[str, Any]:
    """Load real processed, cleaned, EDA, and evaluation tables."""
    return {
        "recording_inspection": pd.read_csv(PROCESSED_DIR / "recording_inspection.csv"),
        "channel_summary": pd.read_csv(PROCESSED_DIR / "channel_summary.csv"),
        "features_1s": pd.read_csv(PROCESSED_DIR / "features_engineered_1s.csv"),
        "cleaned_windows": pd.read_parquet(CLEANED_DIR / "cleaned_windows_1s.parquet"),
        "cleaned_ts": pd.read_parquet(CLEANED_DIR / "cleaned_timeseries_100hz.parquet"),
        "outlier_audit": pd.read_csv(CLEANED_DIR / "outlier_audit.csv"),
        "cleaning_summary": json.loads((CLEANED_DIR / "cleaning_summary.json").read_text(encoding="utf-8")),
        "eda_summary": json.loads((REPORTS_DIR / "eda_summary.json").read_text(encoding="utf-8")),
        "cv_results": json.loads((MODELS_DIR / "all_models_cv_results.json").read_text(encoding="utf-8")),
    }


@st.cache_resource(show_spinner=False)
def get_model_artifacts() -> dict[str, Any]:
    """Load saved ML pipelines and metadata."""
    return load_model_artifacts(MODELS_DIR)
