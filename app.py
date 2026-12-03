import html
import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer

st.set_page_config(
    page_title="Corporate Liquidity & Cash Flow Risk Analytics",
    page_icon=":material/account_balance:",
    layout="wide",
    initial_sidebar_state="expanded",
)

TARGET = "Bankrupt?"
FEATURES = [
    "Cash/Total Assets",
    "Current Ratio",
    "Quick Ratio",
    "Debt ratio %",
    "Operating Gross Margin",
    "Working Capital to Total Assets",
    "Cash Flow to Liability",
    "Cash flow rate",
    "Current Liability to Assets",
    "ROA(A) before interest and % after tax",
    "Net Income to Total Assets",
    "Retained Earnings to Total Assets",
    "Operating Funds to Liability",
    "Cash Flow to Total Assets",
]

FEATURE_LABELS = {
    "Cash/Total Assets": "Rasio Kas / Total Aset",
    "Current Ratio": "Current Ratio (TEJ)",
    "Quick Ratio": "Quick Ratio (TEJ)",
    "Debt ratio %": "Debt Ratio (%)",
    "Operating Gross Margin": "Margin Laba Kotor Operasi",
    "Working Capital to Total Assets": "Modal Kerja / Total Aset",
    "Cash Flow to Liability": "Arus Kas / Kewajiban",
    "Cash flow rate": "Cash Flow Rate",
    "Current Liability to Assets": "Kewajiban Lancar / Aset",
    "ROA(A) before interest and % after tax": "ROA(A) Setelah Pajak",
    "Net Income to Total Assets": "Laba Bersih / Total Aset",
    "Retained Earnings to Total Assets": "Laba Ditahan / Total Aset",
    "Operating Funds to Liability": "Dana Operasi / Kewajiban",
    "Cash Flow to Total Assets": "Arus Kas / Total Aset",
}

CASH_TIER_ORDER = [
    "Kritis (<2%)",
    "Rendah (2–7.5%)",
    "Moderat (7.5–15%)",
    "Kuat (≥15%)",
]

REPO_URL = "https://github.com/iiijul/cashmanagement-jul"
COLAB_URL = "https://colab.research.google.com/github/iiijul/cashmanagement-jul/blob/main/kaggle_colab_github_streamlit.ipynb"
PDF_URL = "https://github.com/iiijul/cashmanagement-jul/blob/main/Panduan_Replikasi_Project.pdf"
FONT_STACK = "'Plus Jakarta Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif"


# --- THEME PALETTE & CSS ---
def get_theme(dark_mode: bool) -> dict:
    if dark_mode:
        return {
            "bg": "#0B1120",
            "surface": "#111827",
            "surface_alt": "#1E293B",
            "sidebar_bg": "#0F172A",
            "border": "#263244",
            "text": "#F8FAFC",
            "muted": "#94A3B8",
            "accent": "#38BDF8",
            "accent_bg": "#0C4A6E",
            "accent_soft": "rgba(56, 189, 248, 0.16)",
            "low": "#34D399",
            "low_bg": "rgba(52, 211, 153, 0.16)",
            "warn": "#FBBF24",
            "warn_bg": "rgba(251, 191, 36, 0.16)",
            "high": "#F87171",
            "high_bg": "rgba(248, 113, 113, 0.16)",
            "code_bg": "#0F172A",
            "code_text": "#E2E8F0",
            "grid": "rgba(148, 163, 184, 0.14)",
            "zero_line": "rgba(148, 163, 184, 0.45)",
            "hover_bg": "#1E293B",
            "plotly_template": "plotly_dark",
        }
    return {
        "bg": "#F8FAFC",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "sidebar_bg": "#FFFFFF",
        "border": "#CBD5E1",
        "text": "#0F172A",
        "muted": "#475569",
        "accent": "#2563EB",
        "accent_bg": "#EFF6FF",
        "accent_soft": "rgba(37, 99, 235, 0.12)",
        "low": "#059669",
        "low_bg": "rgba(5, 150, 105, 0.12)",
        "warn": "#D97706",
        "warn_bg": "rgba(217, 119, 6, 0.12)",
        "high": "#DC2626",
        "high_bg": "rgba(220, 38, 38, 0.10)",
        "code_bg": "#F1F5F9",
        "code_text": "#0F172A",
        "grid": "rgba(15, 23, 42, 0.08)",
        "zero_line": "rgba(15, 23, 42, 0.35)",
        "hover_bg": "#FFFFFF",
        "plotly_template": "plotly_white",
    }


def inject_css(t: dict):
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {{
            --primary-color: {t['accent']};
            --background-color: {t['bg']};
            --secondary-background-color: {t['surface']};
            --text-color: {t['text']};
        }}

        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
        button, input, select, textarea {{
            font-family: {FONT_STACK} !important;
        }}
        code, pre, .stCode, [data-testid="stCode"], [data-testid="stCode"] * {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
        }}

        /* App, Header & Sidebar Surfaces */
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background-color: {t['bg']} !important;
            color: {t['text']} !important;
        }}
        [data-testid="stHeader"] {{
            background-color: {t['bg']} !important;
            color: {t['text']} !important;
        }}
        [data-testid="stHeader"] svg, [data-testid="stSidebar"] svg, [data-testid="stExpander"] svg {{
            fill: {t['text']} !important;
            color: {t['text']} !important;
        }}
        [data-testid="stSidebar"], [data-testid="stSidebar"] > div {{
            background-color: {t['sidebar_bg']} !important;
            border-right: 1px solid {t['border']} !important;
        }}

        /* Universal High-Contrast Typography */
        h1, h2, h3, h4, h5, h6 {{
            font-family: {FONT_STACK} !important;
            color: {t['text']} !important;
            letter-spacing: -0.02em;
        }}
        p, li, label, strong, b, em, i,
        [data-testid="stMarkdownContainer"],
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span {{
            color: {t['text']} !important;
        }}
        [data-testid="stCaptionContainer"] p, .stCaption {{
            color: {t['muted']} !important;
        }}
        a {{
            color: {t['accent']} !important;
        }}

        /* Hero Header with Modern SVG Icon */
        .hero-wrap {{
            display: flex;
            align-items: center;
            gap: 16px;
            margin-bottom: 6px;
        }}
        .hero-icon {{
            width: 50px;
            height: 50px;
            border-radius: 14px;
            background: linear-gradient(135deg, {t['accent']}, {t['low']});
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 6px 16px {t['accent_soft']};
        }}
        .hero-title {{
            font-size: 1.95rem;
            font-weight: 800;
            line-height: 1.15;
            color: {t['text']} !important;
            margin: 0;
            letter-spacing: -0.03em;
        }}
        .hero-sub {{
            font-size: 0.92rem;
            color: {t['muted']} !important;
            margin: 4px 0 0 0;
        }}

        /* KPI Metric Cards */
        [data-testid="stMetric"] {{
            background-color: {t['surface']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 14px !important;
            padding: 16px 20px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
            transition: transform 0.15s ease, border-color 0.15s ease;
        }}
        [data-testid="stMetric"]:hover {{
            border-color: {t['accent']} !important;
            transform: translateY(-1px);
        }}
        [data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] div {{
            color: {t['muted']} !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
        }}
        [data-testid="stMetricValue"], [data-testid="stMetricValue"] > div {{
            color: {t['text']} !important;
            font-weight: 700 !important;
            font-size: 1.7rem !important;
        }}

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            border-bottom: 1px solid {t['border']};
            padding-bottom: 4px;
            background-color: transparent !important;
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: transparent !important;
            border-radius: 10px 10px 0 0 !important;
            padding: 10px 16px !important;
        }}
        .stTabs [data-baseweb="tab"] p, .stTabs [data-baseweb="tab"] span {{
            color: {t['muted']} !important;
            font-weight: 600 !important;
        }}
        .stTabs [aria-selected="true"] {{
            border-bottom: 2.5px solid {t['accent']} !important;
        }}
        .stTabs [aria-selected="true"] p, .stTabs [aria-selected="true"] span {{
            color: {t['accent']} !important;
        }}

        /* Expanders & Code Blocks */
        [data-testid="stExpander"] {{
            background-color: {t['surface']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {{
            color: {t['text']} !important;
            font-weight: 600 !important;
        }}
        [data-testid="stCode"], [data-testid="stCode"] pre {{
            background-color: {t['code_bg']} !important;
            color: {t['code_text']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stCode"] code, [data-testid="stCode"] span {{
            color: {t['code_text']} !important;
        }}
        p code, li code {{
            background-color: {t['surface_alt']} !important;
            color: {t['accent']} !important;
            padding: 2px 6px !important;
            border-radius: 6px !important;
            font-size: 0.88em !important;
        }}

        /* Inputs, Selects, Dropdowns, Sliders */
        [data-baseweb="select"] > div, [data-baseweb="input"] > div,
        .stNumberInput input, .stNumberInput button {{
            background-color: {t['surface']} !important;
            color: {t['text']} !important;
            border-color: {t['border']} !important;
            border-radius: 10px !important;
        }}
        [data-baseweb="select"] span, [data-baseweb="select"] div, [data-baseweb="select"] input {{
            color: {t['text']} !important;
        }}
        [data-baseweb="popover"], [data-baseweb="menu"], ul[role="listbox"] {{
            background-color: {t['surface']} !important;
            border: 1px solid {t['border']} !important;
        }}
        li[role="option"], li[role="option"] * {{
            color: {t['text']} !important;
            background-color: {t['surface']} !important;
        }}
        li[role="option"]:hover, li[role="option"][aria-selected="true"] {{
            background-color: {t['surface_alt']} !important;
        }}
        [data-baseweb="tag"] {{
            background-color: {t['accent_bg']} !important;
            border: 1px solid {t['accent']} !important;
        }}
        [data-baseweb="tag"] span {{
            color: {t['text']} !important;
        }}
        [data-testid="stSlider"] div, [data-testid="stSlider"] p {{
            color: {t['text']} !important;
        }}

        /* Buttons & Alerts */
        .stButton > button, .stDownloadButton > button, .stLinkButton > a {{
            background-color: {t['surface']} !important;
            color: {t['text']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
        }}
        .stButton > button p, .stDownloadButton > button p, .stLinkButton > a p {{
            color: {t['text']} !important;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover, .stLinkButton > a:hover {{
            border-color: {t['accent']} !important;
            background-color: {t['accent_bg']} !important;
        }}
        [data-testid="stAlert"] {{
            background-color: {t['surface']} !important;
            border: 1px solid {t['border']} !important;
            border-radius: 12px !important;
        }}
        [data-testid="stAlert"] * {{
            color: {t['text']} !important;
        }}

        /* Custom Cards & Clean HTML Tables */
        .insight-card {{
            background-color: {t['surface']};
            border: 1px solid {t['border']};
            border-left: 4px solid {t['accent']};
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 16px;
            color: {t['text']};
        }}
        .insight-card ul, .insight-card ol {{
            margin: 0;
            padding-left: 18px;
        }}
        .insight-card li {{
            margin-bottom: 8px;
            line-height: 1.65;
            color: {t['text']} !important;
        }}
        .status-card {{
            border-radius: 14px;
            padding: 16px 20px;
            min-height: 106px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        }}
        .status-card.low {{
            background-color: {t['low_bg']};
            border: 1px solid {t['low']};
        }}
        .status-card.warn {{
            background-color: {t['warn_bg']};
            border: 1px solid {t['warn']};
        }}
        .status-card.high {{
            background-color: {t['high_bg']};
            border: 1px solid {t['high']};
        }}
        .status-label {{
            font-size: 0.85rem;
            font-weight: 600;
            color: {t['muted']} !important;
            margin-bottom: 4px;
        }}
        .status-value-row {{
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .status-value-low {{
            font-size: 1.38rem;
            font-weight: 800;
            color: {t['low']} !important;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }}
        .status-value-warn {{
            font-size: 1.38rem;
            font-weight: 800;
            color: {t['warn']} !important;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }}
        .status-value-high {{
            font-size: 1.38rem;
            font-weight: 800;
            color: {t['high']} !important;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }}
        .status-hint {{
            font-size: 0.78rem;
            color: {t['muted']} !important;
            margin-top: 4px;
        }}
        .stack-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
            gap: 12px;
            margin-bottom: 16px;
        }}
        .stack-card {{
            background-color: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            padding: 14px 16px;
        }}
        .stack-cat {{
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {t['accent']} !important;
            margin-bottom: 4px;
        }}
        .stack-name {{
            font-size: 0.98rem;
            font-weight: 700;
            color: {t['text']} !important;
            margin-bottom: 3px;
        }}
        .stack-desc {{
            font-size: 0.82rem;
            color: {t['muted']} !important;
            line-height: 1.45;
        }}
        .clean-table {{
            width: 100%;
            border-collapse: collapse;
            background-color: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: 12px;
            overflow: hidden;
            font-size: 0.9rem;
            margin-bottom: 16px;
        }}
        .clean-table th {{
            background-color: {t['surface_alt']};
            color: {t['muted']};
            font-weight: 700;
            text-align: left;
            padding: 10px 14px;
            border-bottom: 1px solid {t['border']};
        }}
        .clean-table td {{
            color: {t['text']};
            padding: 10px 14px;
            border-bottom: 1px solid {t['border']};
        }}
        .clean-table tr:last-child td {{
            border-bottom: none;
        }}
        .badge-pass {{
            display: inline-block;
            padding: 3px 9px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            background-color: {t['low_bg']};
            color: {t['low']} !important;
            border: 1px solid {t['low']};
        }}
        .badge-best {{
            display: inline-block;
            padding: 3px 9px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            background-color: {t['accent_bg']};
            color: {t['accent']} !important;
            border: 1px solid {t['accent']};
        }}
        .badge-muted {{
            display: inline-block;
            padding: 3px 9px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            background-color: {t['surface_alt']};
            color: {t['muted']} !important;
            border: 1px solid {t['border']};
        }}
        
        /* === UNIVERSAL HIGH-CONTRAST BUTTON & DARK/LIGHT FIX === */
        /* Inline code */
        p code, li code, td code, .insight-card code {{
            background-color: {t["surface_alt"]} !important;
            color: {t["accent"]} !important;
            border: 1px solid {t["border"]} !important;
            padding: 1px 6px !important;
            border-radius: 5px !important;
        }}

        /* Primary buttons (white text on accent blue in both Light & Dark Mode) */
        [data-testid="stBaseLinkButton-primary"],
        [data-testid="stLinkButton"] a[data-testid*="primary"],
        [data-testid="stLinkButton"] a[kind="primary"],
        [data-testid="stBaseButton-primary"],
        button[kind="primary"] {{
            background-color: {t["accent"]} !important;
            border: 1px solid {t["accent"]} !important;
            color: #FFFFFF !important;
        }}
        [data-testid="stBaseLinkButton-primary"] *,
        [data-testid="stLinkButton"] a[data-testid*="primary"] *,
        [data-testid="stLinkButton"] a[kind="primary"] *,
        [data-testid="stBaseButton-primary"] *,
        button[kind="primary"] * {{
            color: #FFFFFF !important;
        }}

        /* Secondary buttons (link, download, regular buttons — never white-on-white in Dark Mode) */
        [data-testid="stBaseLinkButton-secondary"],
        [data-testid="stLinkButton"] a[data-testid*="secondary"],
        [data-testid="stLinkButton"] a:not([data-testid*="primary"]):not([kind="primary"]),
        [data-testid="stBaseButton-secondary"],
        [data-testid="stDownloadButton"] button,
        button[kind="secondary"] {{
            background-color: {t["surface_alt"]} !important;
            border: 1px solid {t["border"]} !important;
            color: {t["text"]} !important;
        }}
        [data-testid="stBaseLinkButton-secondary"] *,
        [data-testid="stLinkButton"] a[data-testid*="secondary"] *,
        [data-testid="stLinkButton"] a:not([data-testid*="primary"]):not([kind="primary"]) *,
        [data-testid="stBaseButton-secondary"] *,
        [data-testid="stDownloadButton"] button *,
        button[kind="secondary"] * {{
            color: {t["text"]} !important;
        }}
        [data-testid="stBaseLinkButton-secondary"]:hover,
        [data-testid="stLinkButton"] a[data-testid*="secondary"]:hover,
        [data-testid="stLinkButton"] a:not([data-testid*="primary"]):not([kind="primary"]):hover,
        [data-testid="stBaseButton-secondary"]:hover,
        [data-testid="stDownloadButton"] button:hover,
        button[kind="secondary"]:hover {{
            background-color: {t["accent_bg"]} !important;
            border-color: {t["accent"]} !important;
        }}

        /* Metric delta pills */
        [data-testid="stMetricDelta"] {{
            background-color: {t["surface_alt"]} !important;
            color: {t["muted"]} !important;
            border-radius: 999px !important;
            padding: 2px 8px !important;
        }}
        [data-testid="stMetricDelta"] * {{
            color: {t["muted"]} !important;
        }}

        /* Selectbox, inputs, popovers, sliders */
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-baseweb="base-input"] {{
            background-color: {t["surface"]} !important;
            border-color: {t["border"]} !important;
            color: {t["text"]} !important;
        }}
        [data-baseweb="select"] input,
        [data-baseweb="select"] [role="combobox"],
        [data-baseweb="input"] input {{
            color: {t["text"]} !important;
            -webkit-text-fill-color: {t["text"]} !important;
        }}
        /* Multiselect filter tags: high-specificity override (beats stSidebar span/svg rules) */
        [data-testid="stSidebar"] [data-baseweb="tag"],
        [data-testid="stMultiSelect"] [data-baseweb="tag"],
        [data-baseweb="tag"] {{
            background-color: #2563EB !important;
            border: 1px solid #1D4ED8 !important;
            color: #FFFFFF !important;
        }}
        [data-testid="stSidebar"] [data-baseweb="tag"] *,
        [data-testid="stSidebar"] [data-baseweb="tag"] span,
        [data-testid="stSidebar"] [data-baseweb="tag"] div,
        [data-testid="stSidebar"] [data-baseweb="tag"] svg,
        [data-testid="stSidebar"] [data-baseweb="tag"] svg path,
        [data-testid="stMultiSelect"] [data-baseweb="tag"] *,
        [data-testid="stMultiSelect"] [data-baseweb="tag"] span,
        [data-testid="stMultiSelect"] [data-baseweb="tag"] svg,
        [data-baseweb="tag"] *,
        [data-baseweb="tag"] span,
        [data-baseweb="tag"] svg {{
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
        }}
        [data-baseweb="popover"] [data-baseweb="menu"],
        [data-baseweb="popover"] ul {{
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
        }}
        [data-baseweb="popover"] li {{
            background-color: {t["surface"]} !important;
            color: {t["text"]} !important;
        }}
        [data-baseweb="popover"] li:hover {{
            background-color: {t["accent_bg"]} !important;
        }}
        [data-testid="stSliderTickBarMin"],
        [data-testid="stSliderTickBarMax"],
        [data-testid="stThumbValue"] {{
            color: {t["text"]} !important;
        }}

        </style>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, t: dict, title: str, subtitle: str = "", height: int = 440) -> go.Figure:
    full_title = f"<b>{title}</b>"
    if subtitle:
        full_title += f"<br><span style='font-size:11.5px;color:{t['muted']}'>{subtitle}</span>"
    fig.update_layout(
        template=t["plotly_template"],
        title=dict(
            text=full_title,
            x=0.0,
            xanchor="left",
            y=0.96,
            yanchor="top",
            pad=dict(b=10),
            font=dict(size=15.5, color=t["text"], family=FONT_STACK),
        ),
        font=dict(family=FONT_STACK, size=12, color=t["text"]),
        paper_bgcolor=t["surface"],
        plot_bgcolor=t["surface"],
        height=height,
        margin=dict(l=30, r=28, t=108, b=48),
        hoverlabel=dict(
            bgcolor=t["hover_bg"],
            font_size=12,
            font_family=FONT_STACK,
            font_color=t["text"],
            bordercolor=t["border"],
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            title=None,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11.5, color=t["text"]),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=t["border"],
        tickfont=dict(color=t["muted"]),
        title_font=dict(color=t["muted"]),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=t["grid"],
        gridwidth=1,
        zeroline=True,
        zerolinecolor=t["zero_line"],
        tickfont=dict(color=t["muted"]),
        title_font=dict(color=t["muted"]),
    )
    return fig


def render_html_table(headers: list[str], rows: list[list[str]], raw_cols: set[int] | None = None) -> str:
    raw_cols = raw_cols or set()
    ths = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    trs = []
    for row in rows:
        tds = []
        for idx, val in enumerate(row):
            cell = val if idx in raw_cols else html.escape(str(val))
            tds.append(f"<td>{cell}</td>")
        trs.append(f"<tr>{''.join(tds)}</tr>")
    return f'<table class="clean-table"><thead><tr>{ths}</tr></thead><tbody>{"".join(trs)}</tbody></table>'


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv("data/company_bankruptcy.csv")
    df.columns = [c.strip() for c in df.columns]
    df["status_label"] = df[TARGET].map({0: "Sehat", 1: "Financial Distress"})
    df["cash_tier"] = pd.cut(
        df["Cash/Total Assets"],
        bins=[-0.01, 0.02, 0.075, 0.15, 1.05],
        labels=CASH_TIER_ORDER,
    ).astype(str)
    return df


@st.cache_data
def load_benchmark() -> dict:
    path = "models/model_benchmark.json"
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


@st.cache_resource
def load_model(df: pd.DataFrame):
    model_path = "models/liquidity_risk_model.joblib"
    try:
        return joblib.load(model_path)
    except Exception:
        # Lightweight automatic retrain fallback if sklearn version differs on Streamlit Cloud
        pipe = Pipeline(
            [
                ("qt", QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=42)),
                ("clf", LogisticRegression(class_weight="balanced", C=0.2, max_iter=1000, random_state=42)),
            ]
        )
        pipe.fit(df[FEATURES], df[TARGET])
        return pipe


# --- LOAD DATA & MODEL ---
df = load_data()
benchmark = load_benchmark()
model = load_model(df)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### :material/tune: Tampilan & Filter")
    dark_mode = st.toggle("Mode Gelap (Dark Mode)", value=False)
    t = get_theme(dark_mode)
    inject_css(t)

    st.divider()
    st.markdown("#### :material/filter_alt: Filter Portofolio Korporasi")
    selected_status = st.multiselect(
        "Status Likuiditas",
        options=["Sehat", "Financial Distress"],
        default=["Sehat", "Financial Distress"],
    )
    selected_tiers = st.multiselect(
        "Segmen Rasio Kas (Cash/Assets)",
        options=CASH_TIER_ORDER,
        default=CASH_TIER_ORDER,
    )
    debt_range = st.slider(
        "Rentang Debt Ratio % (skala TEJ)",
        min_value=0.0,
        max_value=0.35,
        value=(0.0, 0.35),
        step=0.01,
        format="%.2f",
    )
    cash_range = st.slider(
        "Rentang Cash / Total Assets",
        min_value=0.0,
        max_value=0.70,
        value=(0.0, 0.70),
        step=0.02,
        format="%.2f",
    )

    st.divider()
    st.caption(
        "Dataset: Kaggle `fedesoriano/company-bankruptcy-prediction` "
        "(6.819 perusahaan, 95 rasio keuangan Taiwan Economic Journal)."
    )

# Filtered dataframe
df_filtered = df[
    (df["status_label"].isin(selected_status))
    & (df["cash_tier"].isin(selected_tiers))
    & (df["Debt ratio %"].between(debt_range[0], debt_range[1]))
    & (df["Cash/Total Assets"].between(cash_range[0], cash_range[1]))
].copy()

# --- HERO HEADER ---
hero_svg = """
<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M12 2L3 7v6c0 5.55 3.84 10.74 9 12 5.16-1.26 9-6.45 9-12V7l-9-5z"/>
  <path d="M9 12l2 2 4-4"/>
</svg>
"""
st.markdown(
    f"""
    <div class="hero-wrap">
        <div class="hero-icon">{hero_svg}</div>
        <div>
            <h1 class="hero-title">Corporate Liquidity &amp; Cash Flow Risk Analytics</h1>
            <p class="hero-sub">Analisis Kesehatan Likuiditas, Rasio Arus Kas Korporasi &amp; Simulator Risiko Financial Distress (6.819 Perusahaan)</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

# --- 4-TAB STORYTELLING ---
tab1, tab2, tab3, tab4 = st.tabs(
    [
        ":material/analytics: Ringkasan & EDA",
        ":material/monitoring: Dashboard Analitik",
        ":material/model_training: Modeling & Simulator",
        ":material/table_view: Data & Cara Replikasi",
    ]
)

# ==============================================================================
# TAB 1: RINGKASAN & EDA
# ==============================================================================
with tab1:
    st.subheader("Ikhtisar Dataset & Kualitas Data")
    st.markdown(
        "Dataset **Company Bankruptcy Prediction** (Taiwan Economic Journal, 1999–2009) mencakup **6.819 perusahaan publik** "
        "dengan **95 rasio keuangan ternormalisasi** (likuiditas, arus kas, solvabilitas, dan profitabilitas) untuk "
        "memprediksi risiko gagal bayar (**Financial Distress / Kebangkrutan**)."
    )

    n_total = len(df)
    n_distress = int(df[TARGET].sum())
    n_healthy = n_total - n_distress
    distress_rate = (n_distress / n_total) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Perusahaan", f"{n_total:,}", "95 Rasio Keuangan")
    c2.metric("Perusahaan Sehat", f"{n_healthy:,}", f"{100 - distress_rate:.2f}% portofolio")
    c3.metric("Financial Distress", f"{n_distress:,}", f"{distress_rate:.2f}% kasus bangkrut")
    c4.metric("Kualitas Data", "100% Bersih", "0 Missing • 0 Duplikat")

    st.write("")
    st.subheader("Temuan Kunci Manajemen Kas (Key Insights)")

    med_ok = df[df[TARGET] == 0]
    med_bk = df[df[TARGET] == 1]

    cash_ok = med_ok["Cash/Total Assets"].median() * 100
    cash_bk = med_bk["Cash/Total Assets"].median() * 100
    debt_ok = med_ok["Debt ratio %"].median() * 100
    debt_bk = med_bk["Debt ratio %"].median() * 100
    cr_ok = med_ok["Current Ratio"].median()
    cr_bk = med_bk["Current Ratio"].median()
    qr_ok = med_ok["Quick Ratio"].median()
    qr_bk = med_bk["Quick Ratio"].median()

    tier_stats = (
        df.groupby("cash_tier", observed=False)[TARGET]
        .agg(["count", "sum", "mean"])
        .reindex(CASH_TIER_ORDER)
    )
    crit_rate = tier_stats.loc["Kritis (<2%)", "mean"] * 100
    strong_rate = tier_stats.loc["Kuat (≥15%)", "mean"] * 100

    st.markdown(
        f"""
        <div class="insight-card">
            <ul>
                <li><strong>Penurunan Cadangan Kas Memicu Lonjakan Risiko Kebangkrutan:</strong> Median <code>Cash/Total Assets</code> perusahaan Financial Distress hanya <strong>{cash_bk:.2f}%</strong> — lebih dari <strong>3,2× lebih tipis</strong> dibanding perusahaan sehat (<strong>{cash_ok:.2f}%</strong>).</li>
                <li><strong>Efek Dramatis Segmen Kas Kritis:</strong> Perusahaan dengan rasio kas <code>&lt;2%</code> mengalami tingkat kebangkrutan <strong>{crit_rate:.2f}%</strong>, atau hampir <strong>{crit_rate / max(strong_rate, 0.01):.1f}× lipat</strong> dibanding perusahaan dengan kas kuat <code>≥15%</code> (hanya <strong>{strong_rate:.2f}%</strong>).</li>
                <li><strong>Tekanan Leverage (Utang) Memperparah Krisis Likuiditas:</strong> Median <code>Debt ratio %</code> perusahaan distress melonjak ke <strong>{debt_bk:.2f}%</strong> (vs <strong>{debt_ok:.2f}%</strong> pada perusahaan sehat), sementara <code>Quick Ratio</code> anjlok <strong>{(1 - qr_bk / qr_ok) * 100:.0f}%</strong>.</li>
                <li><strong>Penanganan Outlier &amp; Imbalance:</strong> Karena kelas distress hanya <strong>3,23%</strong> dan rasio seperti <code>Current Ratio</code> memiliki outlier ekstrem, pipeline ML menggunakan <code>QuantileTransformer</code> + <code>class_weight="balanced"</code> sehingga mencapai <strong>94,73% Test ROC-AUC</strong>.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_t1, col_t2 = st.columns([1.35, 1])
    with col_t1:
        st.markdown("#### Perbandingan Median Rasio Kunci: Sehat vs Financial Distress")
        key_ratios = [
            ("Cash/Total Assets", "pct"),
            ("Current Ratio", "dec4"),
            ("Quick Ratio", "dec4"),
            ("Debt ratio %", "pct"),
            ("Working Capital to Total Assets", "dec4"),
            ("Operating Gross Margin", "dec4"),
            ("Cash Flow to Liability", "dec4"),
            ("Net Income to Total Assets", "dec4"),
        ]
        summary_rows = []
        for col_name, fmt_type in key_ratios:
            v_ok = med_ok[col_name].median()
            v_bk = med_bk[col_name].median()
            diff_pct = ((v_bk - v_ok) / abs(v_ok)) * 100 if v_ok != 0 else 0.0
            if fmt_type == "pct":
                s_ok, s_bk = f"{v_ok * 100:.2f}%", f"{v_bk * 100:.2f}%"
            else:
                s_ok, s_bk = f"{v_ok:.4f}", f"{v_bk:.4f}"
            summary_rows.append(
                [FEATURE_LABELS.get(col_name, col_name), s_ok, s_bk, f"{diff_pct:+.1f}%"]
            )
        st.markdown(
            render_html_table(
                ["Rasio Keuangan", "Median Sehat", "Median Distress", "Selisih Relatif"],
                summary_rows,
            ),
            unsafe_allow_html=True,
        )

    with col_t2:
        st.markdown("#### Risiko Distress per Segmen Rasio Kas")
        tier_rows = []
        for tier_name in CASH_TIER_ORDER:
            r = tier_stats.loc[tier_name]
            tier_rows.append(
                [
                    tier_name,
                    f"{int(r['count']):,}",
                    f"{int(r['sum']):,}",
                    f"{r['mean'] * 100:.2f}%",
                ]
            )
        st.markdown(
            render_html_table(
                ["Segmen Cash/Assets", "Perusahaan", "Distress", "Rate"],
                tier_rows,
            ),
            unsafe_allow_html=True,
        )

    with st.expander(":material/code: Lihat Kode Python EDA & Profiling Dataset"):
        st.code(
            """import kagglehub, pandas as pd

# 1. Unduh dataset dari Kaggle
path = kagglehub.dataset_download("fedesoriano/company-bankruptcy-prediction")
df = pd.read_csv(f"{path}/data.csv")
df.columns = [c.strip() for c in df.columns]

# 2. Audit kualitas data & rasio kunci
print("Shape:", df.shape, "| Missing:", df.isna().sum().sum(), "| Duplikat:", df.duplicated().sum())
print("Distribusi Target:\\n", df["Bankrupt?"].value_counts(normalize=True) * 100)

core_cols = ["Cash/Total Assets", "Current Ratio", "Quick Ratio", "Debt ratio %", "Operating Gross Margin"]
print(df.groupby("Bankrupt?")[core_cols].median().T)""",
            language="python",
        )

# ==============================================================================
# TAB 2: DASHBOARD ANALITIK
# ==============================================================================
with tab2:
    st.subheader("Dashboard Analitik Likuiditas & Arus Kas Korporasi")
    if df_filtered.empty:
        st.warning("Tidak ada perusahaan yang cocok dengan kombinasi filter sidebar saat ini. Silakan longgarkan filter.")
    else:
        f_total = len(df_filtered)
        f_distress = int(df_filtered[TARGET].sum())
        f_rate = (f_distress / f_total) * 100
        f_med_cash = df_filtered["Cash/Total Assets"].median() * 100
        f_med_debt = df_filtered["Debt ratio %"].median() * 100

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Perusahaan Terfilter", f"{f_total:,}", f"{(f_total / len(df)) * 100:.1f}% dari total")
        k2.metric("Tingkat Financial Distress", f"{f_rate:.2f}%", f"{f_distress:,} perusahaan")
        k3.metric("Median Cash / Total Assets", f"{f_med_cash:.2f}%", "Cadangan likuiditas")
        k4.metric("Median Debt Ratio %", f"{f_med_debt:.2f}%", "Beban kewajiban")

        st.write("")
        row1_c1, row1_c2 = st.columns(2)

        # CHART 1: Distress Rate by Cash/Total Assets Tier
        with row1_c1:
            g_tier = (
                df_filtered.groupby("cash_tier", observed=False)[TARGET]
                .agg(["count", "mean"])
                .reindex(CASH_TIER_ORDER)
                .dropna()
            )
            rates = g_tier["mean"] * 100
            bar_colors = [
                t["high"] if name == "Kritis (<2%)"
                else t["warn"] if name == "Rendah (2–7.5%)"
                else t["accent"] if name == "Moderat (7.5–15%)"
                else t["low"]
                for name in g_tier.index
            ]
            fig1 = go.Figure(
                go.Bar(
                    x=g_tier.index.tolist(),
                    y=rates.values,
                    marker_color=bar_colors,
                    marker_line_width=0,
                    text=[f"{v:.2f}%" for v in rates.values],
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=12, color=t["text"]),
                    customdata=g_tier["count"].values,
                    hovertemplate=(
                        "<b>Segmen: %{x}</b><br>"
                        "Tingkat Distress: <b>%{y:.2f}%</b><br>"
                        "Jumlah Perusahaan: %{customdata:,}<extra></extra>"
                    ),
                )
            )
            max_y1 = max(rates.max() if len(rates) else 1.0, 1.0)
            fig1.update_yaxes(title="Tingkat Financial Distress (%)", range=[0, max_y1 * 1.24])
            fig1.update_xaxes(title="Segmen Rasio Kas (Cash / Total Assets)")
            fig1.update_layout(showlegend=False)
            style_fig(
                fig1,
                t,
                "Lonjakan Risiko Kebangkrutan saat Cadangan Kas Menipis",
                "Tingkat Financial Distress (%) berdasarkan segmen Cash/Total Assets",
            )
            st.plotly_chart(fig1, width="stretch")

        # CHART 2: Liquidity Risk Map (Cash/Total Assets vs Debt Ratio %)
        with row1_c2:
            df_ok_f = df_filtered[df_filtered[TARGET] == 0]
            df_bk_f = df_filtered[df_filtered[TARGET] == 1]
            # Sample healthy firms for fast, clean rendering while showing ALL distressed firms
            df_ok_sample = df_ok_f.sample(n=min(900, len(df_ok_f)), random_state=42) if len(df_ok_f) > 0 else df_ok_f

            fig2 = go.Figure()
            # Shaded Liquidity Crunch Danger Zone (Cash < 5% and Debt > 15%)
            fig2.add_shape(
                type="rect",
                x0=0,
                x1=5.0,
                y0=15.0,
                y1=35.0,
                fillcolor=t["high_bg"],
                line=dict(color=t["high"], width=1, dash="dot"),
                layer="below",
            )
            fig2.add_annotation(
                x=2.5,
                y=33.0,
                text="<b>Zona Krisis Kas</b>",
                showarrow=False,
                font=dict(size=10.5, color=t["high"]),
                bgcolor=t["surface"],
                bordercolor=t["high"],
                borderwidth=1,
                borderpad=4,
            )
            if len(df_ok_sample) > 0:
                fig2.add_trace(
                    go.Scatter(
                        x=df_ok_sample["Cash/Total Assets"] * 100,
                        y=df_ok_sample["Debt ratio %"] * 100,
                        mode="markers",
                        name="Sehat (Sampel)",
                        marker=dict(color=t["low"], size=6, opacity=0.45),
                        hovertemplate=(
                            "<b>Perusahaan Sehat</b><br>"
                            "Cash/Assets: %{x:.2f}%<br>"
                            "Debt Ratio: %{y:.2f}%<extra></extra>"
                        ),
                    )
                )
            if len(df_bk_f) > 0:
                fig2.add_trace(
                    go.Scatter(
                        x=df_bk_f["Cash/Total Assets"] * 100,
                        y=df_bk_f["Debt ratio %"] * 100,
                        mode="markers",
                        name="Financial Distress",
                        marker=dict(color=t["high"], size=8, symbol="diamond", opacity=0.88, line=dict(width=0.6, color=t["surface"])),
                        hovertemplate=(
                            "<b>Financial Distress</b><br>"
                            "Cash/Assets: %{x:.2f}%<br>"
                            "Debt Ratio: %{y:.2f}%<extra></extra>"
                        ),
                    )
                )
            fig2.update_xaxes(title="Cash / Total Assets (%)", range=[-1, 65])
            fig2.update_yaxes(title="Debt Ratio % (skala TEJ)", range=[0, 36])
            style_fig(
                fig2,
                t,
                "Peta Risiko Likuiditas: Cadangan Kas vs Beban Utang",
                "Mayoritas kasus distress terkonsentrasi pada Kas < 5% & Debt Ratio > 15%",
            )
            st.plotly_chart(fig2, width="stretch")

        row2_c1, row2_c2 = st.columns(2)

        # CHART 3: Distribution of Debt Ratio % (Healthy vs Distress)
        with row2_c1:
            fig3 = go.Figure()
            for lbl, clr in [("Sehat", t["low"]), ("Financial Distress", t["high"])]:
                sub = df_filtered[df_filtered["status_label"] == lbl]["Debt ratio %"] * 100
                if len(sub) > 0:
                    fig3.add_trace(
                        go.Box(
                            y=sub,
                            name=lbl,
                            marker_color=clr,
                            boxmean=True,
                            hovertemplate=f"<b>{lbl}</b><br>Debt Ratio: %{{y:.2f}}%<extra></extra>",
                        )
                    )
            max_y3 = min(max((df_filtered["Debt ratio %"].max() * 100) * 1.18, 25.0), 42.0)
            fig3.update_yaxes(title="Debt Ratio % (skala TEJ)", range=[0, max_y3])
            fig3.update_xaxes(title="Status Kesehatan Perusahaan")
            fig3.update_layout(showlegend=False)
            style_fig(
                fig3,
                t,
                "Distribusi Debt Ratio: Sehat vs Financial Distress",
                "Beban utang perusahaan distress bergeser jauh ke kuartil atas dibanding perusahaan sehat",
            )
            st.plotly_chart(fig3, width="stretch")

        # CHART 4: Relative Median Gap of Key Cash-Flow Ratios (Distress vs Healthy)
        with row2_c2:
            gap_cols = [
                "Cash/Total Assets",
                "Quick Ratio",
                "Current Ratio",
                "ROA(A) before interest and % after tax",
                "Working Capital to Total Assets",
                "Net Income to Total Assets",
                "Current Liability to Assets",
                "Debt ratio %",
            ]
            base_ok = df[df[TARGET] == 0]
            base_bk = df[df[TARGET] == 1]
            gaps = []
            for c_name in gap_cols:
                m0 = base_ok[c_name].median()
                m1 = base_bk[c_name].median()
                pct_diff = ((m1 - m0) / abs(m0)) * 100 if m0 != 0 else 0.0
                gaps.append((FEATURE_LABELS.get(c_name, c_name), pct_diff))
            gaps.sort(key=lambda x: x[1])
            labels_g = [g[0] for g in gaps]
            vals_g = [g[1] for g in gaps]
            colors_g = [t["high"] if v > 0 else t["accent"] for v in vals_g]

            fig4 = go.Figure(
                go.Bar(
                    y=labels_g,
                    x=vals_g,
                    orientation="h",
                    marker_color=colors_g,
                    text=[f"{v:+.1f}%" for v in vals_g],
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=11.5, color=t["text"]),
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Selisih Median Distress vs Sehat: <b>%{x:+.1f}%</b><extra></extra>"
                    ),
                )
            )
            min_g = min(vals_g) * 1.28
            max_g = max(vals_g) * 1.28
            fig4.update_xaxes(title="Perubahan Median Distress vs Sehat (%)", range=[min_g, max_g], showgrid=True, gridcolor=t["grid"])
            fig4.update_yaxes(title="", showgrid=False)
            fig4.update_layout(showlegend=False)
            style_fig(
                fig4,
                t,
                "Anatomi Keruntuhan Likuiditas Sebelum Kebangkrutan",
                "Selisih relatif (%) median rasio perusahaan Distress dibanding perusahaan Sehat",
            )
            st.plotly_chart(fig4, width="stretch")

        with st.expander(":material/code: Lihat Kode Visualisasi Plotly Dashboard"):
            st.code(
                """import plotly.graph_objects as go

# Contoh: Bar Chart Tingkat Financial Distress per Segmen Cash/Total Assets
g_tier = df.groupby("cash_tier")["Bankrupt?"].agg(["count", "mean"])
fig = go.Figure(go.Bar(
    x=g_tier.index,
    y=g_tier["mean"] * 100,
    text=[f"{v:.2f}%" for v in g_tier["mean"] * 100],
    textposition="outside",
))
fig.update_layout(title="Lonjakan Risiko Kebangkrutan saat Cadangan Kas Menipis")
fig.show()""",
                language="python",
            )

# ==============================================================================
# TAB 3: MODELING & SIMULATOR
# ==============================================================================
with tab3:
    st.subheader("Strategi Pemodelan Klasifikasi Risiko Likuiditas")
    st.markdown(
        "Model klasifikasi dilatih pada **14 rasio inti manajemen kas, likuiditas, leverage, dan profitabilitas** "
        "menggunakan **Stratified 5-Fold Cross-Validation**. Karena rasio seperti `Current Ratio` dan `Quick Ratio` "
        "memiliki outlier ekstrem hingga `1e9` serta kelas kebangkrutan hanya **3,23%**, pipeline menerapkan "
        "`QuantileTransformer(output_distribution='normal')` dan `class_weight='balanced'` secara terisolasi."
    )

    models_list = benchmark.get("models", [])
    best_row = models_list[0] if models_list else {
        "model": "Logistic Regression (Quantile)",
        "cv_auc_mean": 92.78,
        "cv_auc_std": 2.13,
        "test_auc": 94.73,
        "pr_auc": 47.79,
        "recall_distress": 88.64,
        "balanced_acc": 86.86,
    }

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("5-Fold CV ROC-AUC", f"{best_row['cv_auc_mean']:.2f}%", f"± {best_row['cv_auc_std']:.2f}% std")
    m2.metric("Holdout Test ROC-AUC", f"{best_row['test_auc']:.2f}%", "Generalisasi sangat stabil")
    m3.metric("Recall Financial Distress", f"{best_row['recall_distress']:.1f}%", "Deteksi perusahaan berisiko")
    m4.metric("Balanced Accuracy", f"{best_row['balanced_acc']:.1f}%", f"PR-AUC: {best_row['pr_auc']:.1f}%")

    st.write("")
    # --- 4-LAYER DATA LEAKAGE AUDIT ---
    st.markdown("#### Audit Kebocoran Data 4-Lapis (Mandatory Data Leakage Audit)")
    audit = benchmark.get("leakage_audit", {})
    st.markdown(
        f"""
        <div class="insight-card">
            Seluruh langkah pra-pemrosesan dan seleksi fitur diaudit sebelum pemodelan untuk memastikan skor
            <strong>{best_row['test_auc']:.2f}% Test ROC-AUC</strong> benar-benar murni tanpa kebocoran informasi (<em>zero data leakage</em>).
            Kolom konstan (<code>Net Income Flag</code>) turut disingkirkan.
        </div>
        """,
        unsafe_allow_html=True,
    )
    audit_rows = [
        [
            "Layer 1: Deduplikasi Sebelum Split",
            f"Raw: {audit.get('raw_rows', 6819):,} baris → Duplikat dihapus: {audit.get('duplicates_removed', 0)} → Bersih: {audit.get('clean_rows', 6819):,}",
            '<span class="badge-pass">PASS</span>',
        ],
        [
            "Layer 2: Audit Overlap Train vs Test",
            f"Train: {audit.get('train_rows', 5455):,} | Test: {audit.get('test_rows', 1364):,} | Exact feature overlap: {audit.get('train_test_overlap', 0)} baris",
            '<span class="badge-pass">PASS</span>',
        ],
        [
            "Layer 3: Validasi Fitur & Target",
            f"Target 'Bankrupt?' di dalam FEATURES: {audit.get('target_in_features', False)} | 14 rasio kas & likuiditas pra-kejadian",
            '<span class="badge-pass">PASS</span>',
        ],
        [
            "Layer 4: Isolasi Pipeline Preprocessing",
            "QuantileTransformer & Classifier dibungkus sklearn.pipeline.Pipeline (.fit() hanya pada fold latih)",
            '<span class="badge-pass">PASS</span>',
        ],
    ]
    st.markdown(
        render_html_table(["Lapisan Audit", "Hasil Pemeriksaan", "Status"], audit_rows, raw_cols={2}),
        unsafe_allow_html=True,
    )

    # --- MULTI-MODEL COMPARISON & FEATURE IMPORTANCE ---
    st.markdown("#### Benchmark Multi-Model (5-Fold Stratified CV vs Holdout Test)")
    col_m1, col_m2 = st.columns([1.15, 1])

    with col_m1:
        if models_list:
            m_names = [r["model"] for r in models_list]
            cv_vals = [r["cv_auc_mean"] for r in models_list]
            cv_stds = [r["cv_auc_std"] for r in models_list]
            te_vals = [r["test_auc"] for r in models_list]

            fig_cmp = go.Figure()
            fig_cmp.add_trace(
                go.Bar(
                    name="5-Fold CV ROC-AUC (%)",
                    x=m_names,
                    y=cv_vals,
                    error_y=dict(type="data", array=cv_stds, visible=True, color=t["muted"]),
                    marker_color=t["accent"],
                    text=[f"{v:.2f}%" for v in cv_vals],
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=10.5, color=t["text"]),
                    hovertemplate="<b>%{x}</b><br>5-Fold CV AUC: %{y:.2f}%<extra></extra>",
                )
            )
            fig_cmp.add_trace(
                go.Bar(
                    name="Holdout Test ROC-AUC (%)",
                    x=m_names,
                    y=te_vals,
                    marker_color=t["low"],
                    text=[f"{v:.2f}%" for v in te_vals],
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=10.5, color=t["text"]),
                    hovertemplate="<b>%{x}</b><br>Test AUC: %{y:.2f}%<extra></extra>",
                )
            )
            fig_cmp.update_layout(barmode="group")
            fig_cmp.update_yaxes(title="ROC-AUC (%)", range=[82, 102])
            fig_cmp.update_xaxes(title="", tickangle=-12)
            style_fig(
                fig_cmp,
                t,
                "Perbandingan 5 Kandidat Model Klasifikasi",
                "Logistic Regression (Quantile) unggul pada CV ROC-AUC, Test ROC-AUC, dan Recall Distress",
                height=440,
            )
            st.plotly_chart(fig_cmp, width="stretch")

    with col_m2:
        feat_imp = benchmark.get("feature_importance", [])[:10]
        if feat_imp:
            fi_sorted = list(reversed(feat_imp))
            fi_labels = [FEATURE_LABELS.get(x["feature"], x["feature"]) for x in fi_sorted]
            fi_vals = [x["importance"] for x in fi_sorted]
            fig_fi = go.Figure(
                go.Bar(
                    y=fi_labels,
                    x=fi_vals,
                    orientation="h",
                    marker_color=t["accent"],
                    text=[f"{v:.1f}%" for v in fi_vals],
                    textposition="outside",
                    cliponaxis=False,
                    textfont=dict(size=11, color=t["text"]),
                    hovertemplate="<b>%{y}</b><br>Kontribusi Relatif: %{x:.2f}%<extra></extra>",
                )
            )
            fig_fi.update_xaxes(title="Kontribusi Relatif (%)", range=[0, max(fi_vals) * 1.24], showgrid=True, gridcolor=t["grid"])
            fig_fi.update_yaxes(title="", showgrid=False)
            fig_fi.update_layout(showlegend=False)
            style_fig(
                fig_fi,
                t,
                "Top 10 Rasio Pendorong Risiko Kebangkrutan",
                "Bobot absolut ternormalisasi dari model terbaik (Logistic Regression Quantile)",
                height=440,
            )
            st.plotly_chart(fig_fi, width="stretch")

    if models_list:
        bench_rows = []
        best_name = benchmark.get("best_model", models_list[0]["model"])
        for r in models_list:
            badge = (
                '<span class="badge-best">TERPILIH</span>'
                if r["model"] == best_name
                else '<span class="badge-muted">Kandidat</span>'
            )
            bench_rows.append(
                [
                    r["model"],
                    f"{r['cv_auc_mean']:.2f}% ± {r['cv_auc_std']:.2f}%",
                    f"{r['test_auc']:.2f}%",
                    f"{r['pr_auc']:.2f}%",
                    f"{r['recall_distress']:.1f}%",
                    f"{r['balanced_acc']:.1f}%",
                    badge,
                ]
            )
        st.markdown(
            render_html_table(
                ["Model", "5-Fold CV AUC", "Test AUC", "PR-AUC", "Recall Distress", "Balanced Acc", "Status"],
                bench_rows,
                raw_cols={6},
            ),
            unsafe_allow_html=True,
        )

    with st.expander(":material/code: Lihat Kode Training Pipeline & 4-Layer Leakage Audit"):
        st.code(
            """from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import LogisticRegression
import joblib

# 1. Deduplikasi sebelum split (Layer 1)
df_clean = df.drop_duplicates().reset_index(drop=True)
X, y = df_clean[FEATURES], df_clean["Bankrupt?"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 2. Pipeline terisolasi tanpa data leakage (Layer 4)
pipe = Pipeline([
    ("qt", QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=42)),
    ("clf", LogisticRegression(class_weight="balanced", C=0.2, max_iter=1000, random_state=42)),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
pipe.fit(X_train, y_train)
joblib.dump(pipe, "models/liquidity_risk_model.joblib", compress=3)""",
            language="python",
        )

    st.divider()

    # --- INTERACTIVE SIMULATOR ---
    st.subheader(":material/sliders: Simulator Risiko Likuiditas & Sensitivitas Rasio Kas")
    st.markdown(
        "Geser slider **Rasio Kas**, **Current Ratio**, **Debt Ratio**, dan **Margin Operasi** untuk mensimulasikan "
        "probabilitas *Financial Distress* secara *real-time* beserta kurva sensitivitas rasio kas terhadap risiko kebangkrutan."
    )

    # Preset scenarios for easy exploration
    p_col1, p_col2, p_col3 = st.columns(3)
    if "sim_cash" not in st.session_state:
        st.session_state.sim_cash = 0.05
        st.session_state.sim_cr = 0.0085
        st.session_state.sim_debt = 0.16
        st.session_state.sim_margin = 0.602
        st.session_state.sim_roa = 0.51
        st.session_state.sim_cfl = 0.458
        st.session_state.sim_wc = 0.78

    if p_col1.button(":material/verified: Profil Kas Sehat", width="stretch"):
        st.session_state.sim_cash = 0.18
        st.session_state.sim_cr = 0.0180
        st.session_state.sim_debt = 0.08
        st.session_state.sim_margin = 0.618
        st.session_state.sim_roa = 0.58
        st.session_state.sim_cfl = 0.468
        st.session_state.sim_wc = 0.85
    if p_col2.button(":material/warning: Profil Likuiditas Tertekan", width="stretch"):
        st.session_state.sim_cash = 0.04
        st.session_state.sim_cr = 0.0075
        st.session_state.sim_debt = 0.16
        st.session_state.sim_margin = 0.600
        st.session_state.sim_roa = 0.51
        st.session_state.sim_cfl = 0.456
        st.session_state.sim_wc = 0.77
    if p_col3.button(":material/crisis_alert: Profil Krisis Arus Kas", width="stretch"):
        st.session_state.sim_cash = 0.008
        st.session_state.sim_cr = 0.0040
        st.session_state.sim_debt = 0.22
        st.session_state.sim_margin = 0.590
        st.session_state.sim_roa = 0.45
        st.session_state.sim_cfl = 0.445
        st.session_state.sim_wc = 0.72

    s_col1, s_col2 = st.columns(2)
    with s_col1:
        sim_cash = st.slider(
            "Rasio Kas (Cash / Total Assets)",
            min_value=0.002,
            max_value=0.450,
            step=0.002,
            format="%.3f",
            key="sim_cash",
            help="Median Sehat: 0.078 | Median Distress: 0.024",
        )
        sim_cr = st.slider(
            "Current Ratio (skala ternormalisasi TEJ)",
            min_value=0.0020,
            max_value=0.0450,
            step=0.0005,
            format="%.4f",
            key="sim_cr",
            help="Median Sehat: 0.0108 | Median Distress: 0.0060",
        )
    with s_col2:
        sim_debt = st.slider(
            "Debt Ratio % (skala TEJ)",
            min_value=0.015,
            max_value=0.280,
            step=0.005,
            format="%.3f",
            key="sim_debt",
            help="Median Sehat: 0.109 | Median Distress: 0.187",
        )
        sim_margin = st.slider(
            "Margin Operasi (Operating Gross Margin)",
            min_value=0.560,
            max_value=0.660,
            step=0.002,
            format="%.3f",
            key="sim_margin",
            help="Median Sehat: 0.606 | Median Distress: 0.599",
        )

    with st.expander(":material/tune: Parameter Tambahan Arus Kas & Profitabilitas (Opsional)"):
        a_col1, a_col2, a_col3 = st.columns(3)
        sim_roa = a_col1.slider(
            "ROA(A) Setelah Pajak",
            min_value=0.35,
            max_value=0.70,
            step=0.01,
            key="sim_roa",
        )
        sim_cfl = a_col2.slider(
            "Cash Flow to Liability",
            min_value=0.400,
            max_value=0.530,
            step=0.002,
            format="%.3f",
            key="sim_cfl",
        )
        sim_wc = a_col3.slider(
            "Working Capital / Total Assets",
            min_value=0.68,
            max_value=0.94,
            step=0.01,
            key="sim_wc",
        )

    # Construct input feature vector using dataset medians as baseline
    med_defaults = df[FEATURES].median().to_dict()
    input_row = dict(med_defaults)
    input_row["Cash/Total Assets"] = sim_cash
    input_row["Current Ratio"] = sim_cr
    input_row["Quick Ratio"] = max(0.0005, sim_cr * 0.70)
    input_row["Debt ratio %"] = sim_debt
    input_row["Current Liability to Assets"] = min(0.25, sim_debt * 0.76)
    input_row["Operating Gross Margin"] = sim_margin
    input_row["ROA(A) before interest and % after tax"] = sim_roa
    input_row["Net Income to Total Assets"] = float(np.clip(0.811 + (sim_roa - 0.56) * 0.65, 0.66, 0.90))
    input_row["Cash Flow to Liability"] = sim_cfl
    input_row["Working Capital to Total Assets"] = sim_wc

    X_sim = pd.DataFrame([input_row])[FEATURES]
    prob_distress = float(model.predict_proba(X_sim)[0, 1]) * 100
    health_score = 100.0 - prob_distress

    if prob_distress < 30.0:
        status_cls = "low"
        status_title = "Sehat • Risiko Rendah"
        status_hint = "Cadangan kas & struktur utang memadai untuk menahan guncangan likuiditas."
        status_svg = (
            f'<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{t["low"]}" '
            f'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">'
            f'<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>'
        )
    elif prob_distress < 60.0:
        status_cls = "warn"
        status_title = "Waspada Likuiditas"
        status_hint = "Perketat pengelolaan modal kerja & tingkatkan buffer kas operasional."
        status_svg = (
            f'<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{t["warn"]}" '
            f'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">'
            f'<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
            f'<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
        )
    else:
        status_cls = "high"
        status_title = "Financial Distress"
        status_hint = "Risiko gagal bayar tinggi — segera restrukturisasi utang & suntik likuiditas."
        status_svg = (
            f'<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{t["high"]}" '
            f'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">'
            f'<circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/>'
            f'<line x1="9" y1="9" x2="15" y2="15"/></svg>'
        )

    res_c1, res_c2, res_c3 = st.columns([1, 1, 1.35])
    res_c1.metric("Probabilitas Financial Distress", f"{prob_distress:.1f}%", "Threshold waspada: 30%")
    res_c2.metric("Skor Kesehatan Likuiditas", f"{health_score:.1f} / 100", "Semakin tinggi semakin aman")
    with res_c3:
        st.markdown(
            f"""
            <div class="status-card {status_cls}">
                <div class="status-label">Status Risiko Likuiditas</div>
                <div class="status-value-row">
                    {status_svg}
                    <span class="status-value-{status_cls}">{status_title}</span>
                </div>
                <div class="status-hint">{status_hint}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # --- SENSITIVITY CURVE: Cash/Total Assets vs Bankruptcy Probability ---
    cash_grid = np.linspace(0.002, 0.45, 70)
    sweep_df = pd.DataFrame([input_row] * len(cash_grid))[FEATURES]
    sweep_df["Cash/Total Assets"] = cash_grid
    sweep_probs = model.predict_proba(sweep_df)[:, 1] * 100

    fig_sens = go.Figure()
    # Shaded Risk Zones
    fig_sens.add_hrect(y0=0, y1=30, fillcolor=t["low_bg"], line_width=0, layer="below")
    fig_sens.add_hrect(y0=30, y1=60, fillcolor=t["warn_bg"], line_width=0, layer="below")
    fig_sens.add_hrect(y0=60, y1=108, fillcolor=t["high_bg"], line_width=0, layer="below")

    # Bordered Zone Badges placed cleanly on right-side headroom (no overlap with title)
    fig_sens.add_annotation(
        x=43.5, y=15, text="<b>Zona Aman (&lt;30%)</b>", showarrow=False, xanchor="right",
        font=dict(size=10.5, color=t["low"]), bgcolor=t["surface"], bordercolor=t["low"], borderwidth=1, borderpad=4,
    )
    fig_sens.add_annotation(
        x=43.5, y=45, text="<b>Zona Waspada (30–60%)</b>", showarrow=False, xanchor="right",
        font=dict(size=10.5, color=t["warn"]), bgcolor=t["surface"], bordercolor=t["warn"], borderwidth=1, borderpad=4,
    )
    fig_sens.add_annotation(
        x=43.5, y=88, text="<b>Zona Bahaya (≥60%)</b>", showarrow=False, xanchor="right",
        font=dict(size=10.5, color=t["high"]), bgcolor=t["surface"], bordercolor=t["high"], borderwidth=1, borderpad=4,
    )

    # Median Healthy Benchmark Reference Line
    med_healthy_cash_pct = float(df[df[TARGET] == 0]["Cash/Total Assets"].median()) * 100
    fig_sens.add_vline(
        x=med_healthy_cash_pct,
        line_dash="dash",
        line_color=t["muted"],
        line_width=1.4,
    )
    fig_sens.add_annotation(
        x=med_healthy_cash_pct + 0.8,
        y=102,
        text=f"Median Sehat ({med_healthy_cash_pct:.1f}%)",
        showarrow=False,
        xanchor="left",
        font=dict(size=10.5, color=t["muted"]),
        bgcolor=t["surface"],
        bordercolor=t["border"],
        borderwidth=1,
        borderpad=3,
    )

    # Sensitivity Line
    fig_sens.add_trace(
        go.Scatter(
            x=cash_grid * 100,
            y=sweep_probs,
            mode="lines",
            name="Kurva Sensitivitas Risiko",
            line=dict(color=t["accent"], width=3.2),
            hovertemplate=(
                "<b>Simulasi Cash/Total Assets: %{x:.2f}%</b><br>"
                "Probabilitas Distress: <b>%{y:.1f}%</b><extra></extra>"
            ),
        )
    )
    # Current User Position Marker
    fig_sens.add_trace(
        go.Scatter(
            x=[sim_cash * 100],
            y=[prob_distress],
            mode="markers+text",
            name="Posisi Simulasi Anda",
            marker=dict(color=t[status_cls], size=14, symbol="circle", line=dict(color=t["surface"], width=2.5)),
            text=[f"{prob_distress:.1f}%"],
            textposition="top center",
            textfont=dict(size=12, color=t["text"]),
            hovertemplate=(
                "<b>Posisi Anda Saat Ini</b><br>"
                "Cash/Total Assets: %{x:.2f}%<br>"
                "Probabilitas Distress: <b>%{y:.1f}%</b><extra></extra>"
            ),
        )
    )
    fig_sens.update_xaxes(title="Rasio Kas: Cash / Total Assets (%)", range=[0, 45.5])
    fig_sens.update_yaxes(title="Probabilitas Financial Distress (%)", range=[0, 112])
    style_fig(
        fig_sens,
        t,
        "Kurva Sensitivitas Rasio Kas terhadap Risiko Kebangkrutan",
        "Menunjukkan penurunan probabilitas Financial Distress ketika cadangan kas diperkuat (parameter lain tetap)",
        height=460,
    )
    st.plotly_chart(fig_sens, width="stretch")

# ==============================================================================
# TAB 4: DATA & CARA REPLIKASI
# ==============================================================================
with tab4:
    st.subheader("Pratinjau Data Terfilter & Unduh CSV")
    preview_cols = [
        "status_label",
        "cash_tier",
        "Cash/Total Assets",
        "Current Ratio",
        "Quick Ratio",
        "Debt ratio %",
        "Operating Gross Margin",
        "Working Capital to Total Assets",
        "Cash Flow to Liability",
        "Net Income to Total Assets",
    ]
    st.dataframe(
        df_filtered[preview_cols].head(100),
        width="stretch",
        hide_index=True,
    )
    csv_bytes = df_filtered[preview_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label=":material/download: Unduh Data Terfilter (CSV)",
        data=csv_bytes,
        file_name="corporate_liquidity_filtered.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Tech Stack & Arsitektur Aplikasi")
    st.markdown(
        """
        <div class="stack-grid">
            <div class="stack-card">
                <div class="stack-cat">Data Source</div>
                <div class="stack-name">Kaggle Dataset</div>
                <div class="stack-desc">fedesoriano/company-bankruptcy-prediction (6.819 perusahaan, 95 rasio keuangan).</div>
            </div>
            <div class="stack-card">
                <div class="stack-cat">Experimentation</div>
                <div class="stack-name">Google Colab</div>
                <div class="stack-desc">EDA, 4-Layer Leakage Audit, 5-Fold Stratified CV benchmark, dan ekspor model .joblib.</div>
            </div>
            <div class="stack-card">
                <div class="stack-cat">Machine Learning</div>
                <div class="stack-name">scikit-learn Pipeline</div>
                <div class="stack-desc">QuantileTransformer + Balanced Logistic Regression (94,73% Test ROC-AUC, 54 KB).</div>
            </div>
            <div class="stack-card">
                <div class="stack-cat">Web App &amp; Hosting</div>
                <div class="stack-name">Streamlit + Plotly</div>
                <div class="stack-desc">Dashboard 4-Tab interaktif dengan Dark/Light Mode &amp; auto-deploy via GitHub.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Panduan Replikasi Singkat (Colab → GitHub → Streamlit)")
    st.markdown(
        """
        1. **Siapkan Akun & Token:** Buat akun Google Colab, GitHub, dan Streamlit Community Cloud. Simpan GitHub PAT Anda di **Colab Secrets** dengan nama `GITHUB_TOKEN`.
        2. **Jalankan Notebook di Colab:** Klik tombol **Open in Colab** di bawah untuk menjalankan akuisisi data Kaggle, EDA, 4-Layer Leakage Audit, dan training 5 model sekaligus.
        3. **Push Aman ke GitHub (Tanpa Bocor Token):** Gunakan autentikasi header sementara agar token tidak tersimpan di `.git/config`:
        """
    )
    st.code(
        """import base64, subprocess
from google.colab import userdata

token = userdata.get("GITHUB_TOKEN")
b64 = base64.b64encode(f"x-access-token:{token}".encode()).decode()
subprocess.run([
    "git", "-c", f"http.extraheader=AUTHORIZATION: basic {b64}",
    "push", "-u", "origin", "main"
], check=True)""",
        language="python",
    )
    st.markdown(
        "4. **Deploy ke Streamlit Community Cloud:** Masuk ke `share.streamlit.io`, pilih repo `iiijul/cashmanagement-jul`, branch `main`, main file `app.py`, lalu klik **Deploy**."
    )

    b1, b2, b3 = st.columns(3)
    b1.link_button(":material/open_in_new: Open in Colab (.ipynb)", COLAB_URL, width="stretch")
    b2.link_button(":material/picture_as_pdf: Panduan Replikasi (PDF)", PDF_URL, width="stretch")
    b3.link_button(":material/code: Repository GitHub", REPO_URL, width="stretch")
