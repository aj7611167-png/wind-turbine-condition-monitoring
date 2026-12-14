"""Shared industrial styling and Plotly helpers for the Wind Turbine Condition Monitoring dashboard."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

PALETTE = {
    "bg": "#0B1120",
    "card": "#111827",
    "border": "#1E293B",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "cyan": "#0EA5E9",
    "green": "#10B981",
    "amber": "#F59E0B",
    "red": "#EF4444",
    "purple": "#8B5CF6",
}

CHANNEL_INFO = {
    "AN3": "Ring gear radial (6 o'clock) — IMI 626B02",
    "AN4": "Ring gear radial (12 o'clock) — IMI 626B02",
    "AN5": "Low-speed shaft (LS-SH) radial — IMI 622B01",
    "AN6": "Intermediate-speed shaft (IMS-SH) radial — IMI 622B01",
    "AN7": "High-speed shaft (HS-SH) radial — IMI 622B01",
    "AN8": "HS-SH upwind bearing radial — IMI 622B01",
    "AN9": "HS-SH downwind bearing radial — IMI 622B01",
    "AN10": "Planet carrier downwind radial — IMI 626B02",
}


def inject_industrial_css() -> None:
    """Apply clean industrial engineering styling across Streamlit widgets and cards."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {PALETTE["bg"]};
            color: {PALETTE["text"]};
        }}
        .ind-header {{
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
            border: 1px solid {PALETTE["border"]};
            border-left: 4px solid {PALETTE["cyan"]};
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        }}
        .ind-header h1 {{
            margin: 0;
            font-size: 1.55rem;
            font-weight: 700;
            color: {PALETTE["text"]};
        }}
        .ind-header p {{
            margin: 0.25rem 0 0 0;
            font-size: 0.92rem;
            color: {PALETTE["muted"]};
        }}
        .kpi-card {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 8px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.75rem;
        }}
        .kpi-label {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {PALETTE["muted"]};
        }}
        .kpi-value {{
            font-size: 1.45rem;
            font-weight: 700;
            margin: 0.2rem 0;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: {PALETTE["muted"]};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="ind-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str, accent: str = PALETTE["cyan"]) -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 3px solid {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color: {accent};">{value}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent dark industrial Plotly styling."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(17, 24, 39, 0.85)",
        plot_bgcolor="rgba(15, 23, 42, 0.9)",
        font=dict(color=PALETTE["text"], size=12),
        height=height,
        margin=dict(l=45, r=25, t=48, b=42),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="#1E293B", zerolinecolor="#334155")
    fig.update_yaxes(gridcolor="#1E293B", zerolinecolor="#334155")
    return fig
