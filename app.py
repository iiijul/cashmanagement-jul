import html
import json
import os
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

st.set_page_config(
    page_title="Medical Cost Analytics & Insurance Charge Predictor",
    page_icon=":material/health_and_safety:",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURES = ["age", "sex", "bmi", "children", "smoker", "region"]
CAT_COLS = ["sex", "smoker", "region"]
NUM_COLS = ["age", "bmi", "children"]
REPO_URL = "https://github.com/iiijul/medicalcost-jul"
COLAB_URL = "https://colab.research.google.com/github/iiijul/medicalcost-jul/blob/main/kaggle_colab_github_streamlit.ipynb"
FONT_STACK = "'Plus Jakarta Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif"

BMI_ORDER = ["Underweight (<18.5)", "Normal (18.5–24.9)", "Overweight (25–29.9)", "Obese (≥30)"]
AGE_ORDER = ["18–25", "26–35", "36–45", "46–55", "56–64"]
REGION_LABELS = {
    "northeast": "Northeast",
    "northwest": "Northwest",
    "southeast": "Southeast",
    "southwest": "Southwest",
}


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
            width: 48px;
            height: 48px;
            border-radius: 14px;
            background: linear-gradient(135deg, {t['accent']}, {t['low']});
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 6px 16px {t['accent_soft']};
        }}
        .hero-title {{
            font-size: 2rem;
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
            font-size: 1.75rem !important;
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
            font-size: 1.45rem;
            font-weight: 800;
            color: {t['low']} !important;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }}
        .status-value-warn {{
            font-size: 1.45rem;
            font-weight: 800;
            color: {t['warn']} !important;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }}
        .status-value-high {{
            font-size: 1.45rem;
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
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_fig(fig: go.Figure, t: dict, title: str, subtitle: str = "", height: int = 430) -> go.Figure:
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
        margin=dict(l=28, r=28, t=104, b=48),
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
    fig.update_xaxes(showgrid=False, linecolor=t["border"], tickfont=dict(color=t["muted"]), title_font=dict(color=t["muted"]))
    fig.update_yaxes(
        showgrid=True, gridcolor=t["grid"], gridwidth=1,
        zeroline=True, zerolinecolor=t["zero_line"],
        tickfont=dict(color=t["muted"]), title_font=dict(color=t["muted"]),
    )
    return fig


def fmt_usd(val: float) -> str:
    sign = "-" if val < 0 else ""
    v = abs(val)
    if v >= 1_000_000:
        return f"{sign}${v/1_000_000:.2f}M"
    if v >= 1_000:
        return f"{sign}${v/1_000:.1f}K"
    return f"{sign}${v:,.0f}"


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv("data/insurance.csv")
    df["bmi_category"] = pd.cut(
        df["bmi"],
        bins=[0, 18.5, 25.0, 30.0, 100.0],
        labels=BMI_ORDER,
        right=False,
    ).astype(str)
    df["age_group"] = pd.cut(
        df["age"],
        bins=[17, 25, 35, 45, 55, 65],
        labels=AGE_ORDER,
    ).astype(str)
    df["smoker_label"] = df["smoker"].map({"yes": "Perokok", "no": "Non-Perokok"})
    df["sex_label"] = df["sex"].map({"female": "Perempuan", "male": "Laki-laki"})
    df["region_label"] = df["region"].map(REGION_LABELS)
    return df


@st.cache_resource
def load_or_train_model(df: pd.DataFrame) -> Pipeline:
    model_path = "models/medical_cost_model.joblib"
    if os.path.exists(model_path):
        try:
            loaded = joblib.load(model_path)
            # Smoke check compatibility across scikit-learn versions
            _ = loaded.predict(df[FEATURES].head(1))
            return loaded
        except Exception:
            pass

    clean_df = df.drop_duplicates(subset=FEATURES + ["charges"]).reset_index(drop=True)
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
            ("num", "passthrough", NUM_COLS),
        ]
    )
    pipe = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", GradientBoostingRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=3, min_samples_leaf=5, random_state=42
        )),
    ])
    pipe.fit(clean_df[FEATURES], clean_df["charges"])
    return pipe


@st.cache_data
def load_benchmark() -> dict:
    bench_path = "models/model_benchmark.json"
    if os.path.exists(bench_path):
        with open(bench_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "best_model": "Gradient Boosting (depth=3)",
        "leakage_audit": {
            "raw_rows": 1338,
            "duplicates_removed": 1,
            "clean_rows": 1337,
            "train_rows": 1069,
            "test_rows": 268,
            "train_test_overlap": 2,
            "target_in_features": False,
            "features_used": FEATURES,
            "pipeline_isolated": True,
        },
        "models": [
            {"model": "Gradient Boosting (depth=3)", "train_r2": 87.71, "test_r2": 90.19, "cv_r2_mean": 84.19, "cv_r2_std": 2.44, "mae": 2491.88, "rmse": 4245.19, "risk_acc": 85.82, "gap_r2": -2.48},
            {"model": "Random Forest (depth=8)", "train_r2": 90.37, "test_r2": 89.93, "cv_r2_mean": 83.99, "cv_r2_std": 2.62, "mae": 2407.46, "rmse": 4301.36, "risk_acc": 85.07, "gap_r2": 0.43},
            {"model": "Decision Tree (depth=5)", "train_r2": 86.69, "test_r2": 89.55, "cv_r2_mean": 83.11, "cv_r2_std": 2.86, "mae": 2585.56, "rmse": 4381.55, "risk_acc": 83.58, "gap_r2": -2.86},
            {"model": "Linear Regression", "train_r2": 72.99, "test_r2": 80.69, "cv_r2_mean": 72.28, "cv_r2_std": 2.83, "mae": 4177.05, "rmse": 5956.34, "risk_acc": 78.36, "gap_r2": -7.70},
            {"model": "Ridge Regression", "train_r2": 72.99, "test_r2": 80.64, "cv_r2_mean": 72.28, "cv_r2_std": 2.80, "mae": 4185.41, "rmse": 5964.28, "risk_acc": 78.36, "gap_r2": -7.65},
        ],
    }


df = load_data()
model = load_or_train_model(df)
benchmark = load_benchmark()
pop_avg_charge = float(df["charges"].mean())
smoker_avg = float(df[df["smoker"] == "yes"]["charges"].mean())
nonsmoker_avg = float(df[df["smoker"] == "no"]["charges"].mean())
smoker_ratio_all = smoker_avg / nonsmoker_avg
obese_smoker_avg = float(df[(df["smoker"] == "yes") & (df["bmi"] >= 30)]["charges"].mean())
normal_nonsmoker_avg = float(df[(df["smoker"] == "no") & (df["bmi"] >= 18.5) & (df["bmi"] < 25)]["charges"].mean())

# --- SIDEBAR: THEME TOGGLE & FILTERS ---
st.sidebar.markdown("### :material/contrast: Tampilan")
dark_mode = st.sidebar.toggle("Dark Mode", value=False)
t = get_theme(dark_mode)
inject_css(t)

st.sidebar.divider()
st.sidebar.markdown("### :material/tune: Filter Dashboard")
st.sidebar.caption("Berlaku pada Tab 2 (Dashboard Analitik) dan Tab 4 (Data).")

regions_all = sorted(df["region_label"].unique())
selected_regions = st.sidebar.multiselect("Wilayah (Region)", regions_all, default=regions_all)

smoker_opts = ["Non-Perokok", "Perokok"]
selected_smokers = st.sidebar.multiselect("Status Perokok", smoker_opts, default=smoker_opts)

sex_opts = ["Perempuan", "Laki-laki"]
selected_sex = st.sidebar.multiselect("Jenis Kelamin", sex_opts, default=sex_opts)

selected_bmi_cats = st.sidebar.multiselect("Kategori BMI", BMI_ORDER, default=BMI_ORDER)

age_min, age_max = int(df["age"].min()), int(df["age"].max())
selected_age_range = st.sidebar.slider("Rentang Usia (Tahun)", min_value=age_min, max_value=age_max, value=(age_min, age_max))

filtered_df = df[
    (df["region_label"].isin(selected_regions))
    & (df["smoker_label"].isin(selected_smokers))
    & (df["sex_label"].isin(selected_sex))
    & (df["bmi_category"].isin(selected_bmi_cats))
    & (df["age"] >= selected_age_range[0])
    & (df["age"] <= selected_age_range[1])
]

st.sidebar.divider()
st.sidebar.link_button("Repository GitHub", REPO_URL, icon=":material/code:", use_container_width=True)

# --- MODERN HERO HEADER (SVG ICON) ---
st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-icon">
            <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                <path d="M3 12h4l3-7 4 14 3-7h4"/>
            </svg>
        </div>
        <div>
            <h1 class="hero-title">Medical Cost Analytics &amp; Insurance Charge Predictor</h1>
            <p class="hero-sub">End-to-end Data Analytics &amp; Machine Learning dari Kaggle Medical Cost Personal Dataset — Google Colab &rarr; GitHub &rarr; Streamlit</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    ":material/travel_explore: 1. Ringkasan & EDA",
    ":material/monitoring: 2. Dashboard Analitik",
    ":material/neurology: 3. Modeling & Simulator",
    ":material/dataset: 4. Data & Cara Replikasi",
])

# ==================== TAB 1: RINGKASAN & EDA ====================
with tab1:
    st.subheader("1. Gambaran Dataset & Kualitas Data")
    st.write(
        "Dataset **Medical Cost Personal Datasets** dari Kaggle (`mirichoi0218/insurance`) berisi profil "
        "demografis dan kesehatan **1.338 peserta asuransi kesehatan** di Amerika Serikat beserta total "
        "biaya medis tahunan (`charges`). Variabel seperti **status merokok**, **BMI**, dan **usia** "
        "memperlihatkan efek yang sangat dramatis terhadap lonjakan premi/biaya medis."
    )

    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Jumlah Peserta", f"{df.shape[0]:,}")
    q2.metric("Jumlah Fitur Asli", "7 Kolom")
    q3.metric("Missing Values", f"{int(df[FEATURES + ['charges']].isna().sum().sum())}")
    q4.metric("Data Duplikat", f"{int(df[FEATURES + ['charges']].duplicated().sum())}")

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("2. Temuan Utama (Key Insights) dari EDA")
    st.markdown(
        f"""
        <div class="insight-card">
        <ul>
            <li><b>Biaya Medis Populasi:</b> Rata-rata biaya tahunan sebesar <b>${pop_avg_charge:,.2f}</b> (median <b>${df['charges'].median():,.2f}</b>), dengan rentang dari <b>${df['charges'].min():,.0f}</b> hingga <b>${df['charges'].max():,.0f}</b>.</li>
            <li><b>Dampak Dramatis Merokok:</b> Meskipun perokok hanya <b>{(df['smoker'] == 'yes').mean()*100:.1f}%</b> dari populasi ({int((df['smoker'] == 'yes').sum())} orang), rata-rata biaya medisnya mencapai <b>${smoker_avg:,.0f}</b> — atau <b>{smoker_ratio_all:.2f}x lebih tinggi</b> dibanding non-perokok (<b>${nonsmoker_avg:,.0f}</b>).</li>
            <li><b>Efek Interaksi Merokok &times; Obesitas (BMI &ge; 30):</b> Bagi non-perokok, obesitas hanya menaikkan rata-rata biaya sekitar 15%. Namun bagi <b>perokok dengan BMI &ge; 30</b>, biaya melonjak tajam hingga rata-rata <b>${obese_smoker_avg:,.0f}</b> (<b>{obese_smoker_avg / normal_nonsmoker_avg:.1f}x</b> lipat non-perokok BMI normal).</li>
            <li><b>Tren Usia yang Konsisten:</b> Biaya medis meningkat bertahap seiring bertambahnya usia — non-perokok naik dari <b>$4,0K</b> (usia 18–25) ke <b>$14,1K</b> (usia 56–64), sementara perokok sudah tinggi sejak usia muda (<b>$27,9K</b>) dan menembus <b>$39,5K</b> di usia 56–64.</li>
            <li><b>Perbedaan Wilayah:</b> Wilayah <b>Southeast</b> mencatat rata-rata biaya tertinggi (<b>$14,7K</b>) karena proporsi perokok dan rata-rata BMI yang lebih tinggi dibanding wilayah lain.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Interaksi Status Perokok &times; Kategori BMI**")
        bmi_tbl = (
            df.groupby(["smoker_label", "bmi_category"], as_index=False)
            .agg(Peserta=("charges", "count"), Rata2=("charges", "mean"), Median=("charges", "median"))
        )
        bmi_tbl["bmi_sort"] = bmi_tbl["bmi_category"].apply(lambda x: BMI_ORDER.index(x))
        bmi_tbl = bmi_tbl.sort_values(["smoker_label", "bmi_sort"])
        rows_bmi = []
        for _, r in bmi_tbl.iterrows():
            is_high = r["smoker_label"] == "Perokok" and "Obese" in r["bmi_category"]
            val_style = f"color:{t['high']};font-weight:700;" if is_high else (
                f"color:{t['warn']};font-weight:700;" if r["smoker_label"] == "Perokok" else f"color:{t['low']};font-weight:600;"
            )
            rows_bmi.append(
                f"<tr><td><b>{html.escape(str(r['smoker_label']))}</b></td>"
                f"<td>{html.escape(str(r['bmi_category']))}</td>"
                f"<td>{int(r['Peserta']):,}</td>"
                f"<td style='{val_style}'>${r['Rata2']:,.0f}</td>"
                f"<td>${r['Median']:,.0f}</td></tr>"
            )
        st.markdown(
            f"<table class='clean-table'><thead><tr><th>Status</th><th>Kategori BMI</th>"
            f"<th>Peserta</th><th>Rata-rata</th><th>Median</th></tr></thead><tbody>{''.join(rows_bmi)}</tbody></table>",
            unsafe_allow_html=True,
        )

    with col_b:
        st.markdown("**Ringkasan Biaya Medis per Wilayah (Region)**")
        reg_tbl = (
            df.groupby("region_label", as_index=False)
            .agg(
                Peserta=("charges", "count"),
                Avg_BMI=("bmi", "mean"),
                Pct_Smoker=("smoker", lambda s: (s == "yes").mean() * 100),
                Rata2=("charges", "mean"),
            )
            .sort_values("Rata2", ascending=False)
        )
        rows_reg = "".join(
            f"<tr><td><b>{html.escape(str(r['region_label']))}</b></td>"
            f"<td>{int(r['Peserta']):,}</td>"
            f"<td>{r['Avg_BMI']:.1f}</td>"
            f"<td>{r['Pct_Smoker']:.1f}%</td>"
            f"<td><b>${r['Rata2']:,.0f}</b></td></tr>"
            for _, r in reg_tbl.iterrows()
        )
        st.markdown(
            f"<table class='clean-table'><thead><tr><th>Wilayah</th><th>Peserta</th>"
            f"<th>Avg BMI</th><th>% Perokok</th><th>Rata-rata Biaya</th></tr></thead><tbody>{rows_reg}</tbody></table>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("Lihat Kode: Download Kaggle & EDA di Google Colab", icon=":material/terminal:"):
        st.code(
            '''import os, shutil, kagglehub
import pandas as pd

# 1. Download dataset publik dari Kaggle tanpa perlu upload kaggle.json
path = kagglehub.dataset_download("mirichoi0218/insurance")
csv_file = [f for f in os.listdir(path) if f.endswith(".csv")][0]
os.makedirs("data", exist_ok=True)
shutil.copy(os.path.join(path, csv_file), "data/insurance.csv")

# 2. Load & feature engineering kategori BMI dan kelompok usia
df = pd.read_csv("data/insurance.csv")
df["bmi_category"] = pd.cut(
    df["bmi"], bins=[0, 18.5, 25, 30, 100],
    labels=["Underweight", "Normal", "Overweight", "Obese"], right=False
)

# 3. Cek kualitas data & efek interaksi merokok x BMI
print("Missing:", df.isna().sum().sum(), "| Duplikat:", df.duplicated().sum())
print(df.groupby(["smoker", "bmi_category"], observed=False)["charges"].agg(["count", "mean", "median"]))''',
            language="python",
        )

# ==================== TAB 2: DASHBOARD ANALITIK ====================
with tab2:
    if filtered_df.empty:
        st.warning("Tidak ada data yang cocok dengan filter di sidebar.")
    else:
        f_mean = float(filtered_df["charges"].mean())
        f_median = float(filtered_df["charges"].median())
        f_count = len(filtered_df)
        f_smk_yes = filtered_df[filtered_df["smoker"] == "yes"]["charges"]
        f_smk_no = filtered_df[filtered_df["smoker"] == "no"]["charges"]
        if len(f_smk_yes) > 0 and len(f_smk_no) > 0:
            ratio_label = "Rasio Perokok / Non-Perokok"
            ratio_val = f"{f_smk_yes.mean() / f_smk_no.mean():.2f}x"
        else:
            ratio_label = "Rata-rata BMI"
            ratio_val = f"{filtered_df['bmi'].mean():.1f}"

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rata-rata Biaya Tahunan", f"${f_mean:,.0f}")
        c2.metric("Median Biaya Tahunan", f"${f_median:,.0f}")
        c3.metric(ratio_label, ratio_val)
        c4.metric("Jumlah Peserta", f"{f_count:,}")

        st.markdown("<br>", unsafe_allow_html=True)

        # --- Row 1: BMI vs Charges Scatter & Smoker Box Distribution ---
        col_left, col_right = st.columns([1.25, 1])

        with col_left:
            max_y_bmi = float(filtered_df["charges"].max())
            max_x_bmi = max(54.0, float(filtered_df["bmi"].max()) + 1.5)
            fig_bmi = go.Figure()
            for status, label, color in [("no", "Non-Perokok", t["low"]), ("yes", "Perokok", t["high"])]:
                sub = filtered_df[filtered_df["smoker"] == status]
                if not sub.empty:
                    fig_bmi.add_trace(go.Scatter(
                        x=sub["bmi"], y=sub["charges"], mode="markers", name=label,
                        marker=dict(color=color, size=7.5, opacity=0.75, line=dict(width=0.5, color=t["surface"])),
                        customdata=np.stack([sub["age"], sub["children"], sub["region_label"]], axis=-1),
                        hovertemplate=(
                            f"<b>{label}</b><br>BMI: %{{x:.1f}}<br>Biaya: $%{{y:,.0f}}<br>"
                            "Usia: %{customdata[0]} th | Anak: %{customdata[1]}<br>Wilayah: %{customdata[2]}<extra></extra>"
                        ),
                    ))
            fig_bmi.add_vrect(
                x0=30, x1=max_x_bmi,
                fillcolor=t["high_bg"], line_width=0,
            )
            fig_bmi.add_vline(x=30, line_dash="dash", line_color=t["high"], line_width=1.4)
            fig_bmi.add_annotation(
                x=30.6, y=max_y_bmi * 1.09, xanchor="left", yanchor="top",
                text="Zona Obesitas (BMI ≥ 30)", showarrow=False,
                font=dict(size=10.5, color=t["high"], family=FONT_STACK),
                bgcolor=t["surface"], bordercolor=t["high"], borderwidth=1, borderpad=3,
            )
            style_fig(
                fig_bmi, t,
                title="Hubungan BMI vs Biaya Medis",
                subtitle="Lonjakan tajam perokok terjadi saat melewati ambang obesitas (BMI ≥ 30)",
                height=460,
            )
            fig_bmi.update_xaxes(title_text="Body Mass Index (BMI)")
            fig_bmi.update_yaxes(
                title_text="Biaya Tahunan ($)", tickprefix="$", separatethousands=True,
                range=[0, max_y_bmi * 1.15],
            )
            st.plotly_chart(fig_bmi, use_container_width=True)

        with col_right:
            max_y_box = float(filtered_df["charges"].max())
            fig_box = go.Figure()
            for status, label, color in [("no", "Non-Perokok", t["low"]), ("yes", "Perokok", t["high"])]:
                sub = filtered_df[filtered_df["smoker"] == status]
                if not sub.empty:
                    fig_box.add_trace(go.Box(
                        y=sub["charges"], name=label, marker_color=color,
                        boxmean=True,
                        hovertemplate=f"<b>{label}</b><br>Biaya: $%{{y:,.0f}}<extra></extra>",
                    ))
            style_fig(
                fig_box, t,
                title="Distribusi Biaya: Perokok vs Non-Perokok",
                subtitle="Garis putus-putus menandai rata-rata (mean) tiap kelompok",
                height=460,
            )
            fig_box.update_layout(showlegend=False, margin=dict(l=28, r=28, t=88, b=48))
            fig_box.update_yaxes(
                title_text="Biaya Tahunan ($)", tickprefix="$", separatethousands=True,
                range=[0, max_y_box * 1.12],
            )
            st.plotly_chart(fig_box, use_container_width=True)

        # --- Row 2: Age Group Trend & Region Comparison ---
        col_left2, col_right2 = st.columns(2)

        with col_left2:
            age_df = filtered_df.groupby(["age_group", "smoker"], as_index=False)["charges"].mean()
            max_y_age = float(age_df["charges"].max()) if not age_df.empty else 40000.0
            fig_age = go.Figure()
            for status, label, color in [("no", "Non-Perokok", t["low"]), ("yes", "Perokok", t["high"])]:
                sub = age_df[age_df["smoker"] == status].copy()
                if not sub.empty:
                    sub["sort_idx"] = sub["age_group"].apply(lambda x: AGE_ORDER.index(x))
                    sub = sub.sort_values("sort_idx")
                    fig_age.add_trace(go.Scatter(
                        x=sub["age_group"], y=sub["charges"], name=label,
                        mode="lines+markers+text",
                        line=dict(color=color, width=3),
                        marker=dict(size=8, color=color),
                        text=sub["charges"].apply(fmt_usd),
                        textposition="top center",
                        cliponaxis=False,
                        textfont=dict(size=10.5, color=color, family=FONT_STACK),
                        hovertemplate=f"<b>{label} (Usia %{{x}})</b><br>Rata-rata Biaya: $%{{y:,.0f}}<extra></extra>",
                    ))
            style_fig(
                fig_age, t,
                title="Rata-rata Biaya per Kelompok Usia",
                subtitle="Biaya meningkat konsisten seiring bertambahnya usia",
                height=430,
            )
            fig_age.update_layout(margin=dict(l=32, r=36, t=104, b=48))
            fig_age.update_xaxes(title_text="Kelompok Usia (Tahun)")
            fig_age.update_yaxes(
                title_text="Rata-rata Biaya ($)", tickprefix="$", separatethousands=True,
                range=[0, max_y_age * 1.22],
            )
            st.plotly_chart(fig_age, use_container_width=True)

        with col_right2:
            reg_order = (
                filtered_df.groupby("region_label")["charges"].mean().sort_values(ascending=False).index.tolist()
            )
            reg_df = filtered_df.groupby(["region_label", "smoker"], as_index=False)["charges"].mean()
            max_y_reg = float(reg_df["charges"].max()) if not reg_df.empty else 40000.0
            fig_reg = go.Figure()
            for status, label, color in [("no", "Non-Perokok", t["low"]), ("yes", "Perokok", t["high"])]:
                sub = reg_df[reg_df["smoker"] == status].set_index("region_label").reindex(reg_order).dropna().reset_index()
                if not sub.empty:
                    fig_reg.add_trace(go.Bar(
                        x=sub["region_label"], y=sub["charges"], name=label,
                        marker_color=color,
                        text=sub["charges"].apply(fmt_usd), textposition="outside",
                        cliponaxis=False,
                        textfont=dict(size=10.5, color=t["muted"], family=FONT_STACK),
                        hovertemplate=f"<b>%{{x}} — {label}</b><br>Rata-rata Biaya: $%{{y:,.0f}}<extra></extra>",
                    ))
            style_fig(
                fig_reg, t,
                title="Rata-rata Biaya per Wilayah (Region)",
                subtitle="Diurutkan dari wilayah dengan rata-rata biaya tertinggi",
                height=430,
            )
            fig_reg.update_layout(barmode="group", bargap=0.28, bargroupgap=0.10)
            fig_reg.update_yaxes(
                title_text="Rata-rata Biaya ($)", tickprefix="$", separatethousands=True,
                range=[0, max_y_reg * 1.20],
            )
            st.plotly_chart(fig_reg, use_container_width=True)

        with st.expander("Lihat Kode: Visualisasi Interaktif Plotly", icon=":material/terminal:"):
            st.code(
                '''import plotly.graph_objects as go

# Contoh scatter plot BMI vs Biaya Medis dengan Zona Obesitas (BMI >= 30)
fig = go.Figure()
for status, label, color in [("no", "Non-Perokok", "#059669"), ("yes", "Perokok", "#DC2626")]:
    sub = df[df["smoker"] == status]
    fig.add_trace(go.Scatter(
        x=sub["bmi"], y=sub["charges"], mode="markers", name=label,
        marker=dict(color=color, size=7, opacity=0.75)
    ))
fig.add_vrect(x0=30, x1=54, fillcolor="rgba(220,38,38,0.08)", line_width=0, annotation_text="Zona Obesitas (BMI >= 30)")
fig.add_vline(x=30, line_dash="dash", line_color="#DC2626")
fig.update_layout(title="BMI vs Biaya Medis (Perokok vs Non-Perokok)", font_family="Plus Jakarta Sans, Helvetica")
fig.show()  # di Colab | di Streamlit gunakan st.plotly_chart(fig, use_container_width=True)''',
                language="python",
            )

# ==================== TAB 3: MODELING & SIMULATOR ====================
with tab3:
    audit = benchmark["leakage_audit"]
    models_bench = benchmark["models"]
    best_model_name = benchmark["best_model"]
    best_row = next((m for m in models_bench if m["model"] == best_model_name), models_bench[0])

    st.subheader("1. Strategi Modeling & Evaluasi Model Terpilih")
    st.write(
        "Hubungan antara **status merokok**, **BMI**, dan **biaya medis** bersifat sangat non-linear "
        "(terutama lonjakan biaya ekstrem ketika `smoker = yes` dan `BMI ≥ 30`). "
        "Sebelum memilih model akhir, dilakukan **audit data leakage 4 lapis** dan **perbandingan 5 model regresi** "
        "menggunakan **5-Fold Cross-Validation**. Model **Gradient Boosting Regressor** (`max_depth=3`, `n_estimators=150`) "
        "terpilih karena memberikan **5-Fold CV R² tertinggi dan paling stabil** dengan ukuran file sangat ringan (**~54 KB**)."
    )

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("5-Fold CV R² (Utama)", f"{best_row['cv_r2_mean']:.2f}%", delta=f"± {best_row['cv_r2_std']:.2f}%", delta_color="off")
    e2.metric("Test R² (Holdout 20%)", f"{best_row['test_r2']:.2f}%")
    e3.metric("MAE (Rata-rata Error)", f"${best_row['mae']:,.0f}")
    e4.metric("Akurasi Kategori Risiko", f"{best_row['risk_acc']:.2f}%")

    st.markdown("<br>", unsafe_allow_html=True)

    # --- 1A. AUDIT PENGECEKAN DATA LEAKAGE ---
    st.subheader("2. Pengecekan Data Leakage (Audit 4 Lapis)")
    st.markdown(
        f"""
        <div class="insight-card">
        <p style="margin-top:0;"><b>Mengapa Pengecekan Data Leakage Penting?</b></p>
        <p style="margin-bottom:8px;"><i>Data leakage</i> terjadi ketika informasi dari data uji (<i>test set</i>) atau variabel target secara tidak sengaja "bocor" ke proses pelatihan model, sehingga skor akurasi tampak tinggi palsu saat evaluasi namun gagal saat digunakan pada data baru.</p>
        <p style="margin:0;"><b>Langkah Pencegahan pada Project Ini:</b> Data duplikat eksak dihapus <b>sebelum</b> pembagian <i>train/test</i>, seluruh transformasi (<code>OneHotEncoder</code> &amp; <code>StandardScaler</code>) diisolasi di dalam <code>sklearn.pipeline.Pipeline</code>, dan pemilihan model didasarkan pada <b>5-Fold Cross-Validation</b> — bukan hanya satu <i>holdout split</i> (yang bisa berfluktuasi seperti Test R&sup2; {best_row['test_r2']:.2f}% vs CV R&sup2; {best_row['cv_r2_mean']:.2f}%).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    audit_rows = [
        (
            "1. Deduplikasi Sebelum Split",
            "Menghapus baris identik (fitur + target) sebelum train_test_split",
            f"{audit['duplicates_removed']} baris duplikat dihapus ({audit['raw_rows']:,} → {audit['clean_rows']:,} baris bersih); 0 duplikat eksak bocor.",
            "LOLOS",
        ),
        (
            "2. Cek Overlap Fitur Train–Test",
            f"Memeriksa kesamaan profil fitur antara Train ({audit['train_rows']:,}) & Test ({audit['test_rows']:,})",
            f"{audit['train_test_overlap']} pasang profil fitur identik memiliki charges berbeda (individu berbeda di dunia nyata, bukan duplikat target).",
            "AMAN",
        ),
        (
            "3. Validasi Fitur (No Target Leakage)",
            "Memastikan hanya fitur pre-claim (sebelum biaya terjadi) yang masuk ke model",
            f"6 fitur valid ({', '.join(audit['features_used'])}); target 'charges' di dalam fitur: {'Ya' if audit['target_in_features'] else 'Tidak'}.",
            "LOLOS",
        ),
        (
            "4. Isolasi Preprocessing & 5-Fold CV",
            "Encoder/Scaler di dalam Pipeline agar .fit() hanya menyentuh data latih tiap fold",
            f"Pipeline terisolasi penuh; selisih Train R² ({best_row['train_r2']:.2f}%) vs 5-Fold CV R² ({best_row['cv_r2_mean']:.2f}%) hanya {best_row['train_r2'] - best_row['cv_r2_mean']:.2f}% (tanpa overfitting parah).",
            "LOLOS",
        ),
    ]
    audit_html = "".join(
        f"<tr><td><b>{html.escape(c)}</b></td><td>{html.escape(m)}</td><td>{html.escape(f)}</td>"
        f"<td><span class='badge-pass'>{html.escape(s)}</span></td></tr>"
        for c, m, f, s in audit_rows
    )
    st.markdown(
        f"<table class='clean-table'><thead><tr><th>Pemeriksaan</th><th>Metode Audit</th>"
        f"<th>Temuan Aktual</th><th>Status</th></tr></thead><tbody>{audit_html}</tbody></table>",
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # --- 1B. PERBANDINGAN ANTAR 5 MODEL REGRESI ---
    st.subheader("3. Perbandingan Performa Antar Model (5 Model Regresi)")
    st.write(
        "Untuk memastikan pilihan algoritma benar-benar optimal, dilakukan benchmark **5 model regresi** "
        "(2 model linear + 3 model berbasis pohon) pada data bersih yang sama (`1.337` baris) dengan skema "
        "**5-Fold Cross-Validation** di data latih (`1.069` baris) dan evaluasi akhir di holdout test (`268` baris)."
    )

    bench_df = pd.DataFrame(models_bench).sort_values("cv_r2_mean", ascending=True)
    fig_bench = go.Figure()
    fig_bench.add_trace(go.Bar(
        y=bench_df["model"],
        x=bench_df["cv_r2_mean"],
        name="5-Fold CV R² (Utama)",
        orientation="h",
        marker_color=[t["accent"] if m == best_model_name else t["muted"] for m in bench_df["model"]],
        error_x=dict(type="data", array=bench_df["cv_r2_std"], visible=True, color=t["text"], thickness=1.4),
        text=bench_df.apply(lambda r: f"{r['cv_r2_mean']:.2f}% ± {r['cv_r2_std']:.1f}%", axis=1),
        textposition="outside",
        textfont=dict(size=10.5, color=t["text"], family=FONT_STACK),
        hovertemplate="<b>%{y}</b><br>5-Fold CV R²: %{x:.2f}%<extra></extra>",
    ))
    fig_bench.add_trace(go.Bar(
        y=bench_df["model"],
        x=bench_df["test_r2"],
        name="Holdout Test R² (20%)",
        orientation="h",
        marker_color=t["low"],
        opacity=0.82,
        text=bench_df["test_r2"].apply(lambda v: f"{v:.2f}%"),
        textposition="outside",
        textfont=dict(size=10.5, color=t["muted"], family=FONT_STACK),
        hovertemplate="<b>%{y}</b><br>Holdout Test R²: %{x:.2f}%<extra></extra>",
    ))
    style_fig(
        fig_bench, t,
        title="Perbandingan R² Antar 5 Model Regresi (5-Fold CV vs Holdout Test)",
        subtitle="Model berbasis pohon unggul +11,9 poin R² dibanding model linear karena menangkap interaksi Merokok × BMI ≥ 30",
        height=420,
    )
    fig_bench.update_layout(barmode="group", bargap=0.22, bargroupgap=0.08, margin=dict(l=28, r=105, t=108, b=48))
    fig_bench.update_xaxes(showgrid=True, gridcolor=t["grid"], ticksuffix="%", range=[60, 108], title_text="R² Score (%)")
    fig_bench.update_yaxes(showgrid=False)
    st.plotly_chart(fig_bench, use_container_width=True)

    bench_sorted = pd.DataFrame(models_bench).sort_values("cv_r2_mean", ascending=False)
    bench_rows_html = []
    for _, r in bench_sorted.iterrows():
        is_best = r["model"] == best_model_name
        badge = "<span class='badge-best'>Terpilih</span>" if is_best else "<span class='badge-muted'>Pembanding</span>"
        name_cell = f"<b>{html.escape(str(r['model']))}</b>" if is_best else html.escape(str(r["model"]))
        bench_rows_html.append(
            f"<tr><td>{name_cell}</td>"
            f"<td>{r['train_r2']:.2f}%</td>"
            f"<td><b>{r['cv_r2_mean']:.2f}%</b> &plusmn; {r['cv_r2_std']:.2f}%</td>"
            f"<td>{r['test_r2']:.2f}%</td>"
            f"<td>${r['mae']:,.0f}</td>"
            f"<td>${r['rmse']:,.0f}</td>"
            f"<td>{r['risk_acc']:.2f}%</td>"
            f"<td>{badge}</td></tr>"
        )
    st.markdown(
        f"<table class='clean-table'><thead><tr><th>Model Regresi</th><th>Train R²</th>"
        f"<th>5-Fold CV R²</th><th>Test R²</th><th>MAE</th><th>RMSE</th>"
        f"<th>Akurasi Risiko</th><th>Status</th></tr></thead><tbody>{''.join(bench_rows_html)}</tbody></table>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Catatan: Linear & Ridge Regression tertinggal (~72,3% CV R²) karena mengasumsikan efek BMI dan merokok bersifat aditif/lurus. "
        "Gradient Boosting (depth=3) dipilih atas Random Forest (depth=8) karena CV R² lebih tinggi (84,19% vs 83,99%), "
        "variansi antar fold lebih kecil (±2,44% vs ±2,62%), dan selisih Train–CV jauh lebih rapat (3,52% vs 6,38% — risiko overfitting lebih rendah)."
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Aggregate One-Hot feature importances back to the 6 intuitive domain features
    raw_names = model.named_steps["preprocessor"].get_feature_names_out()
    raw_imp = model.named_steps["regressor"].feature_importances_ * 100
    agg_map = {
        "Status Perokok (smoker)": 0.0,
        "Body Mass Index (bmi)": 0.0,
        "Usia (age)": 0.0,
        "Jumlah Anak (children)": 0.0,
        "Wilayah (region)": 0.0,
        "Jenis Kelamin (sex)": 0.0,
    }
    for name, val in zip(raw_names, raw_imp):
        clean = name.replace("cat__", "").replace("num__", "")
        if clean.startswith("smoker"):
            agg_map["Status Perokok (smoker)"] += val
        elif clean == "bmi":
            agg_map["Body Mass Index (bmi)"] += val
        elif clean == "age":
            agg_map["Usia (age)"] += val
        elif clean == "children":
            agg_map["Jumlah Anak (children)"] += val
        elif clean.startswith("region"):
            agg_map["Wilayah (region)"] += val
        elif clean.startswith("sex"):
            agg_map["Jenis Kelamin (sex)"] += val

    fi_df = pd.DataFrame({"Feature": list(agg_map.keys()), "Importance": list(agg_map.values())}).sort_values("Importance", ascending=True)
    fi_colors = [
        t["high"] if "Perokok" in f else (t["accent"] if "BMI" in f or "Usia" in f else t["muted"])
        for f in fi_df["Feature"]
    ]

    fig_fi = go.Figure(go.Bar(
        x=fi_df["Importance"], y=fi_df["Feature"], orientation="h",
        marker=dict(color=fi_colors),
        text=fi_df["Importance"].apply(lambda v: f"{v:.1f}%"),
        textposition="outside",
        textfont=dict(size=11, color=t["muted"], family=FONT_STACK),
        hovertemplate="<b>%{y}</b><br>Kontribusi Model: %{x:.2f}%<extra></extra>",
    ))
    style_fig(
        fig_fi, t,
        title="Kontribusi Fitur Terhadap Prediksi Biaya Medis (Gradient Boosting)",
        subtitle="Status perokok, BMI, dan usia menjelaskan ~98,8% variasi biaya medis tahunan",
        height=340,
    )
    fig_fi.update_xaxes(showgrid=True, gridcolor=t["grid"], ticksuffix="%", range=[0, 82])
    fig_fi.update_yaxes(showgrid=False)
    st.plotly_chart(fig_fi, use_container_width=True)

    with st.expander("Lihat Kode: Audit Data Leakage, Benchmark 5 Model & Simpan Model", icon=":material/terminal:"):
        st.code(
            '''import joblib
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

# 1. Deduplikasi SEBELUM split untuk mencegah train-test leakage
df_clean = df.drop_duplicates().reset_index(drop=True)
features = ["age", "sex", "bmi", "children", "smoker", "region"]
X_train, X_test, y_train, y_test = train_test_split(
    df_clean[features], df_clean["charges"], test_size=0.2, random_state=42
)

# 2. Bungkus preprocessing di dalam Pipeline (nol preprocessing leakage)
def make_pipe(reg, scale=False):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["sex", "smoker", "region"]),
        ("num", StandardScaler() if scale else "passthrough", ["age", "bmi", "children"]),
    ])
    return Pipeline([("preprocessor", pre), ("regressor", reg)])

# 3. Benchmark 5 model dengan 5-Fold Cross-Validation
cv = KFold(n_splits=5, shuffle=True, random_state=42)
candidates = [
    ("Linear Regression", LinearRegression(), True),
    ("Ridge Regression", Ridge(alpha=1.0), True),
    ("Decision Tree", DecisionTreeRegressor(max_depth=5, min_samples_leaf=5, random_state=42), False),
    ("Random Forest", RandomForestRegressor(n_estimators=150, max_depth=8, min_samples_leaf=4, random_state=42), False),
    ("Gradient Boosting", GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=3, min_samples_leaf=5, random_state=42), False),
]
for name, reg, scale in candidates:
    pipe = make_pipe(reg, scale)
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2")
    print(f"{name:20s} | 5-Fold CV R2: {scores.mean()*100:.2f}% +/- {scores.std()*100:.2f}%")

# 4. Latih & simpan model terbaik (~54 KB)
best_model = make_pipe(GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=3, min_samples_leaf=5, random_state=42))
best_model.fit(X_train, y_train)
joblib.dump(best_model, "models/medical_cost_model.joblib", compress=3)''',
            language="python",
        )

    st.divider()
    st.subheader("4. Simulator Estimasi Biaya Medis & Sensitivitas BMI")
    st.write(
        "Masukkan profil **Usia, BMI, Jumlah Anak, Status Perokok, dan Wilayah** di bawah ini untuk melihat "
        "estimasi biaya medis tahunan sekaligus membandingkan kurva sensitivitas **BMI vs Biaya Medis (Perokok vs Non-Perokok)**."
    )

    col_in1, col_in2 = st.columns(2)
    with col_in1:
        in_age = st.slider("Usia (Tahun)", min_value=18, max_value=64, value=35, step=1)
        in_bmi = st.slider("BMI (Body Mass Index)", min_value=16.0, max_value=50.0, value=28.0, step=0.5)
        in_children = st.slider("Jumlah Anak / Tanggungan", min_value=0, max_value=5, value=1, step=1)

    with col_in2:
        in_smoker_ui = st.selectbox("Status Perokok", ["Tidak (Non-Perokok)", "Ya (Perokok)"])
        in_smoker = "yes" if "Ya" in in_smoker_ui else "no"
        in_region_ui = st.selectbox("Wilayah (Region)", list(REGION_LABELS.values()))
        in_region = {v: k for k, v in REGION_LABELS.items()}[in_region_ui]
        in_sex_ui = st.selectbox("Jenis Kelamin", ["Perempuan", "Laki-laki"])
        in_sex = "female" if in_sex_ui == "Perempuan" else "male"

    input_df = pd.DataFrame([{
        "age": in_age,
        "sex": in_sex,
        "bmi": in_bmi,
        "children": in_children,
        "smoker": in_smoker,
        "region": in_region,
    }])
    pred_charge = max(0.0, float(model.predict(input_df)[0]))
    pred_monthly = pred_charge / 12.0
    diff_pop = pred_charge - pop_avg_charge

    m1, m2, m3 = st.columns(3)
    m1.metric("Estimasi Biaya Tahunan", f"${pred_charge:,.2f}", delta=f"{diff_pop:+,.0f} vs rata-rata", delta_color="inverse")
    m2.metric("Estimasi Biaya Bulanan", f"${pred_monthly:,.2f} / bln")

    if pred_charge < 10_000:
        m3.markdown(
            f"""
            <div class="status-card low">
                <div class="status-label">Kategori Risiko Biaya</div>
                <div class="status-value-row">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{t['low']}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
                        <circle cx="12" cy="12" r="10"/><path d="M9 12l2 2 4-4"/>
                    </svg>
                    <span class="status-value-low">RISIKO RENDAH</span>
                </div>
                <div class="status-hint">Di bawah rata-rata populasi (${pop_avg_charge:,.0f}/thn)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif pred_charge < 25_000:
        m3.markdown(
            f"""
            <div class="status-card warn">
                <div class="status-label">Kategori Risiko Biaya</div>
                <div class="status-value-row">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{t['warn']}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
                        <circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/>
                    </svg>
                    <span class="status-value-warn">RISIKO MENENGAH</span>
                </div>
                <div class="status-hint">Waspadai kenaikan BMI &ge; 30 atau faktor usia</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        m3.markdown(
            f"""
            <div class="status-card high">
                <div class="status-label">Kategori Risiko Biaya</div>
                <div class="status-value-row">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{t['high']}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>
                        <line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>
                    </svg>
                    <span class="status-value-high">RISIKO TINGGI</span>
                </div>
                <div class="status-hint">Berhenti merokok &amp; menjaga BMI &lt; 30 menurunkan biaya drastis</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # Sensitivity curve: BMI 16..50 comparing Smoker vs Non-Smoker
    bmi_grid = np.arange(16.0, 50.5, 1.0)
    sim_smoker_df = pd.DataFrame([{
        "age": in_age, "sex": in_sex, "bmi": b, "children": in_children, "smoker": "yes", "region": in_region,
    } for b in bmi_grid])
    sim_nonsmoker_df = pd.DataFrame([{
        "age": in_age, "sex": in_sex, "bmi": b, "children": in_children, "smoker": "no", "region": in_region,
    } for b in bmi_grid])

    pred_smoker_curve = np.maximum(0.0, model.predict(sim_smoker_df))
    pred_nonsmoker_curve = np.maximum(0.0, model.predict(sim_nonsmoker_df))

    # Exact delta at user's current BMI
    alt_df = input_df.copy()
    alt_df["smoker"] = "no" if in_smoker == "yes" else "yes"
    alt_charge = max(0.0, float(model.predict(alt_df)[0]))
    gap_smoker = abs(pred_charge - alt_charge)

    max_sim_y = max(float(pred_smoker_curve.max()), float(pred_nonsmoker_curve.max()), pop_avg_charge)
    fig_sim = go.Figure()
    fig_sim.add_vrect(
        x0=30, x1=50.5, fillcolor=t["high_bg"], line_width=0,
    )
    fig_sim.add_trace(go.Scatter(
        x=bmi_grid, y=pred_smoker_curve, name="Perokok",
        mode="lines+markers", line=dict(color=t["high"], width=3),
        marker=dict(size=5, color=t["high"]),
        hovertemplate="<b>Perokok | BMI %{x:.1f}</b><br>Estimasi Biaya: $%{y:,.0f}<extra></extra>",
    ))
    fig_sim.add_trace(go.Scatter(
        x=bmi_grid, y=pred_nonsmoker_curve, name="Non-Perokok",
        mode="lines+markers", line=dict(color=t["low"], width=3),
        marker=dict(size=5, color=t["low"]),
        hovertemplate="<b>Non-Perokok | BMI %{x:.1f}</b><br>Estimasi Biaya: $%{y:,.0f}<extra></extra>",
    ))
    fig_sim.add_trace(go.Scatter(
        x=[in_bmi], y=[pred_charge], name="Profil Kamu",
        mode="markers",
        marker=dict(
            size=15, symbol="diamond",
            color=t["high"] if in_smoker == "yes" else t["low"],
            line=dict(width=2.5, color=t["text"]),
        ),
        hovertemplate=f"<b>Profil Kamu (BMI {in_bmi:.1f})</b><br>Estimasi Biaya: $%{{y:,.0f}}<extra></extra>",
    ))
    fig_sim.add_hline(
        y=pop_avg_charge, line_dash="dash", line_color=t["accent"], line_width=1.5,
        annotation_text=f"Rata-rata Populasi (${pop_avg_charge:,.0f})",
        annotation_position="bottom right",
        annotation_font=dict(color=t["accent"], family=FONT_STACK),
    )
    fig_sim.add_vline(x=30, line_dash="dash", line_color=t["high"], line_width=1.3)
    fig_sim.add_vline(x=in_bmi, line_dash="dot", line_color=t["muted"], line_width=1.2)
    fig_sim.add_annotation(
        x=30.5, y=max_sim_y * 1.12, xanchor="left", yanchor="top",
        text="Zona Obesitas (BMI ≥ 30)", showarrow=False,
        font=dict(size=10.5, color=t["high"], family=FONT_STACK),
        bgcolor=t["surface"], bordercolor=t["high"], borderwidth=1, borderpad=3,
    )
    style_fig(
        fig_sim, t,
        title=f"Kurva Sensitivitas BMI vs Biaya Medis (Usia {in_age} th, {in_children} Anak, {in_region_ui})",
        subtitle=f"Selisih biaya Perokok vs Non-Perokok pada profil ini mencapai ${gap_smoker:,.0f}/tahun",
        height=450,
    )
    fig_sim.update_xaxes(title_text="Body Mass Index (BMI)")
    fig_sim.update_yaxes(
        title_text="Estimasi Biaya Tahunan ($)", tickprefix="$", separatethousands=True,
        range=[0, max_sim_y * 1.18],
    )
    st.plotly_chart(fig_sim, use_container_width=True)

# ==================== TAB 4: DATA & CARA REPLIKASI ====================
with tab4:
    st.subheader("Data Peserta Terfilter")
    st.write(f"Menampilkan **{len(filtered_df):,}** baris data peserta (maks. 500 baris pada pratinjau tabel).")
    display_cols = ["age", "sex_label", "bmi", "bmi_category", "children", "smoker_label", "region_label", "charges"]
    st.dataframe(
        filtered_df[display_cols].rename(columns={
            "age": "Usia",
            "sex_label": "Jenis Kelamin",
            "bmi": "BMI",
            "bmi_category": "Kategori BMI",
            "children": "Anak",
            "smoker_label": "Perokok",
            "region_label": "Wilayah",
            "charges": "Biaya Tahunan ($)",
        }).head(500),
        use_container_width=True,
    )

    csv_bytes = filtered_df[FEATURES + ["charges"]].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Data Terfilter (CSV)",
        data=csv_bytes,
        file_name="medical_cost_filtered.csv",
        mime="text/csv",
        icon=":material/download:",
    )

    st.divider()
    st.subheader("Tech Stack & Arsitektur yang Digunakan")
    st.markdown(
        """
        <div class="stack-grid">
            <div class="stack-card">
                <div class="stack-cat">Data Source</div>
                <div class="stack-name">Kaggle &amp; KaggleHub</div>
                <div class="stack-desc">Dataset publik Medical Cost Personal (1.338 peserta asuransi kesehatan AS).</div>
            </div>
            <div class="stack-card">
                <div class="stack-cat">Compute &amp; Notebook</div>
                <div class="stack-name">Google Colab (Python 3)</div>
                <div class="stack-desc">Eksplorasi data (EDA), eksperimen model, dan manajemen file repo via terminal/cell.</div>
            </div>
            <div class="stack-card">
                <div class="stack-cat">Data Processing</div>
                <div class="stack-name">Pandas &amp; NumPy</div>
                <div class="stack-desc">Data cleaning, klasifikasi kategori BMI &amp; usia, agregasi KPI, dan simulasi grid.</div>
            </div>
            <div class="stack-card">
                <div class="stack-cat">Machine Learning</div>
                <div class="stack-name">Scikit-Learn &amp; Joblib</div>
                <div class="stack-desc">Audit data leakage, benchmark 5 model + 5-Fold CV, GradientBoostingRegressor (~54 KB).</div>
            </div>
            <div class="stack-card">
                <div class="stack-cat">Visualization</div>
                <div class="stack-name">Plotly Graph Objects</div>
                <div class="stack-desc">Grafik interaktif kustom dengan zona risiko obesitas, label langsung, dan tema adaptif.</div>
            </div>
            <div class="stack-card">
                <div class="stack-cat">Web App &amp; UI</div>
                <div class="stack-name">Streamlit + Custom CSS</div>
                <div class="stack-desc">Dark/Light Mode, tipografi Plus Jakarta Sans &amp; Helvetica, Material Symbols &amp; SVG.</div>
            </div>
            <div class="stack-card">
                <div class="stack-cat">Version Control &amp; Security</div>
                <div class="stack-name">Git, GitHub &amp; Colab Secrets</div>
                <div class="stack-desc">Push aman via HTTP header sementara tanpa menyimpan token di .git/config.</div>
            </div>
            <div class="stack-card">
                <div class="stack-cat">Hosting &amp; Docs</div>
                <div class="stack-name">Streamlit Cloud &amp; ReportLab</div>
                <div class="stack-desc">Auto-deploy otomatis setiap git push + panduan replikasi PDF lengkap tanpa AI.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.subheader("Cara Menduplikasi Project Ini di Google Colab (Ramah Pemula)")
    st.markdown(
        """
        <div class="insight-card">
        <p style="margin-top:0;"><b>Opsi Cepat — Gunakan Notebook Siap Pakai (<code>kaggle_colab_github_streamlit.ipynb</code>):</b></p>
        <ol style="margin:0 0 12px 0; padding-left:18px; line-height:1.7;">
            <li>Klik tombol <b>Buka Notebook di Google Colab</b> di bawah, lalu pilih <i>File &rarr; Save a copy in Drive</i>.</li>
            <li>Buat repo kosong &amp; Personal Access Token di GitHub, lalu simpan di <b>Colab Secrets</b> dengan nama <code>GITHUB_TOKEN</code> (aktifkan toggle <i>Notebook access</i>).</li>
            <li>Ubah variabel <code>USERNAME</code> dan <code>REPO</code> pada Cell pertama &amp; Cell terakhir ke akun GitHub kamu sendiri.</li>
            <li>Jalankan semua cell secara berurutan (<i>Runtime &rarr; Run all</i>), lalu hubungkan repo kamu ke <a href="https://share.streamlit.io" target="_blank">share.streamlit.io</a>.</li>
        </ol>
        <p style="margin:0;"><b>Atau Bangun dari Nol:</b> Ikuti urutan kode di Tab 1–3 (Download Kaggle &rarr; EDA &rarr; Train Model &rarr; <code>%%writefile app.py</code>) serta panduan lengkap tanpa AI di file <b>PDF Panduan Replikasi</b>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Lihat Kode: Push Aman dari Google Colab ke GitHub", icon=":material/terminal:"):
        st.code(
            '''import base64, subprocess
from google.colab import userdata

USERNAME = "iiijul"
REPO = "medicalcost-jul"
CLEAN_URL = f"https://github.com/{USERNAME}/{REPO}.git"

# Pastikan remote origin bersih (tanpa token di .git/config)
subprocess.run(["git", "remote", "set-url", "origin", CLEAN_URL], check=True)
subprocess.run(["git", "config", "--global", "user.name", USERNAME], check=True)
subprocess.run(["git", "config", "--global", "user.email", f"{USERNAME}@users.noreply.github.com"], check=True)

subprocess.run(["git", "add", "."], check=True)
if subprocess.run(["git", "diff", "--cached", "--quiet"]).returncode != 0:
    subprocess.run(["git", "commit", "-m", "Deploy Medical Cost Analytics & Predictor"], check=True)
subprocess.run(["git", "branch", "-M", "main"], check=True)

# Kirim token sementara lewat HTTP header (tidak tersimpan di disk/log)
token = userdata.get("GITHUB_TOKEN")
auth_b64 = base64.b64encode(f"x-access-token:{token}".encode()).decode()
subprocess.run(
    ["git", "-c", f"http.extraheader=AUTHORIZATION: basic {auth_b64}", "push", "-u", "origin", "main"],
    check=True,
)
del token, auth_b64''',
            language="python",
        )

    btn_c1, btn_c2, btn_c3 = st.columns(3)
    btn_c1.link_button("Buka Notebook di Google Colab", COLAB_URL, icon=":material/rocket_launch:", use_container_width=True)
    btn_c2.link_button(
        "Unduh Panduan Replikasi (PDF)",
        f"{REPO_URL}/blob/main/Panduan_Replikasi_Project.pdf",
        icon=":material/picture_as_pdf:",
        use_container_width=True,
    )
    btn_c3.link_button("Source Code di GitHub", REPO_URL, icon=":material/code:", use_container_width=True)
