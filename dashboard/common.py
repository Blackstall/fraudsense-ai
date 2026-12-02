"""Shared layout, API client and chart helpers for the Streamlit dashboard."""

from __future__ import annotations

import os
import time

import altair as alt
import pandas as pd
import requests
import streamlit as st

API = os.getenv("FRAUDSENSE_API_URL", "http://127.0.0.1:8000").rstrip("/")

DISCLAIMER = (
    "An independent AI engineering proof of concept developed for professional portfolio and educational "
    "purposes using synthetic or publicly available data. This application is not affiliated with or endorsed "
    "by any financial institution."
)
LEVEL_COLORS = {"Low": "#2F6B4F", "Medium": "#8A5A12", "High": "#9B2C2C"}
LEVEL_SCALE = alt.Scale(domain=list(LEVEL_COLORS), range=list(LEVEL_COLORS.values()))

CSS = """

<style>
  /* Institutional Graphite (see ai-engineering-portfolio/DESIGN.md) */
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@400;500;600&family=Manrope:wght@500;600;700&display=swap');
  :root {--ig-ink:#111820; --ig-graphite:#252B33; --ig-oxford:#254A78; --ig-paper:#F5F4EF; --ig-silver:#D5D9DE; --ig-slate:#5B636D; --ig-mist:#EBECEE;}
  html, body, .stApp, .stMarkdown, [data-testid="stWidgetLabel"], button, input, textarea, select {font-family: 'Inter', 'Segoe UI', sans-serif;}
  .stApp {color: var(--ig-graphite);}
  .stApp :is(p, li, label, input, textarea, button, th, td, a, small, [data-testid="stMarkdownContainer"] span) {font-family: 'Inter', 'Segoe UI', sans-serif;}
  [data-testid="stDecoration"] {display: none;}
  .stApp :not(pre) > code {color: var(--ig-oxford); background: #E3EAF3; border-radius: 2px;}
  h1, h2, h3, h4 {font-family: 'Manrope', 'Inter', sans-serif !important; color: var(--ig-ink) !important; letter-spacing: -0.02em;}
  h1 {font-weight: 600 !important;}
  code, pre, kbd {font-family: 'IBM Plex Mono', Consolas, monospace !important;}
  .stApp {border-top: 3px solid var(--ig-ink);}
  [data-testid="stSidebar"] {background: var(--ig-paper); border-right: 1px solid var(--ig-silver);}
  [data-testid="stSidebarNav"] a {border-radius: 2px;}
  [data-testid="stSidebarNav"] a[aria-current="page"] {background: #E3EAF3; box-shadow: inset 2px 0 0 var(--ig-oxford);}
  [data-testid="stMetric"] {border: 1px solid var(--ig-silver); border-radius: 3px; padding: 12px 16px; background: #fff;}
  [data-testid="stMetricLabel"] p {font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem !important;
                                     text-transform: uppercase; letter-spacing: 0.05em; color: var(--ig-slate);}
  [data-testid="stMetricValue"] {font-family: 'IBM Plex Mono', monospace; font-weight: 500; color: var(--ig-ink); font-variant-numeric: tabular-nums;}
  .stButton button, .stDownloadButton button, .stFormSubmitButton button {border-radius: 3px; font-weight: 500; box-shadow: none;}
  .stButton button[kind="secondary"]:hover, .stDownloadButton button:hover {border-color: var(--ig-graphite); color: var(--ig-ink);}
  [data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {border-radius: 2px !important;}
  [data-baseweb="tab-list"] {gap: 20px; border-bottom: 1px solid var(--ig-silver);}
  [data-baseweb="tab"] {padding-left: 0; padding-right: 0; font-weight: 500;}
  [data-baseweb="tab-highlight"] {background-color: var(--ig-oxford); height: 2px;}
  [data-testid="stExpander"] details {border-radius: 3px; border-color: var(--ig-silver);}
  [data-testid="stDataFrame"], [data-testid="stTable"] {border: 1px solid var(--ig-silver); border-radius: 3px;}
  [data-testid="stAlert"] {border-radius: 3px;}
  hr {border-color: var(--ig-silver) !important;}
  .synthetic {background: var(--ig-paper) !important; color: var(--ig-slate) !important; border: 1px solid var(--ig-silver) !important;
              border-radius: 2px !important; font-family: 'IBM Plex Mono', monospace; font-weight: 500 !important; letter-spacing: 0.08em !important;}
  .muted {color: var(--ig-slate) !important;}
  .badge, .pill {border-radius: 2px !important; font-weight: 500 !important; letter-spacing: 0.02em;}

  .block-container {padding-top: 2.2rem; max-width: 1280px;}
  h1 {font-size: 1.65rem !important; letter-spacing: -0.01em;}
  h2, h3 {letter-spacing: -0.01em;}
  [data-testid="stMetricValue"] {font-size: 1.55rem;}
  .badge {display:inline-block; padding:2px 10px; border-radius:2px; font-weight:600; font-size:0.85rem; color:#fff;}
  .synthetic {background:#F5F4EF; color:#5B636D; border:1px solid #D5D9DE; padding:2px 8px; border-radius:4px;
              font-size:0.75rem; font-weight:600; letter-spacing:0.02em;}
  .muted {color:#5B636D; font-size:0.9rem;}
</style>
"""


def _ig_altair_theme() -> dict:
    """Institutional Graphite chart defaults: Inter labels, hairline grid, no chart border."""
    return {"config": {
        "font": "Inter, Segoe UI, sans-serif",
        "view": {"stroke": None},
        "axisBand": {"grid": False},
        "axis": {"labelColor": "#5B636D", "titleColor": "#252B33", "gridColor": "#E6E8EB", "domainColor": "#D5D9DE",
                 "tickColor": "#D5D9DE", "labelFontSize": 11, "labelFont": "Inter, Segoe UI, sans-serif",
                 "titleFont": "Inter, Segoe UI, sans-serif", "titleFontSize": 11.5, "titleFontWeight": 500},
        "title": {"font": "Manrope, Inter, sans-serif", "color": "#111820"},
        "header": {"labelFont": "Inter, sans-serif", "titleFont": "Inter, sans-serif"},
        "legend": {"labelFont": "Inter, sans-serif", "titleFont": "Inter, sans-serif", "labelColor": "#252B33", "titleColor": "#5B636D", "labelFontSize": 11.5},
        "range": {"category": ["#254A78", "#7C93B2", "#252B33", "#B07A2A", "#4F6F5F", "#A9B1BA"]},
        "bar": {"color": "#254A78"}, "line": {"color": "#254A78"}, "area": {"color": "#254A78"},
    }}


try:  # Altair >= 5.5
    alt.theme.register("institutional_graphite", enable=True)(_ig_altair_theme)
except AttributeError:  # older Altair
    alt.themes.register("institutional_graphite", _ig_altair_theme)
    alt.themes.enable("institutional_graphite")


def setup(title: str, subtitle: str | None = None) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    health = wait_for_api()
    with st.sidebar:
        st.markdown("**FraudSense AI**  \nCorporate transaction risk detection")
        st.markdown('<span class="synthetic">SYNTHETIC DATA ONLY</span>', unsafe_allow_html=True)
        st.caption(f"Model `{health['model_version']}`")
    st.title(title)
    if subtitle:
        st.markdown(f'<p class="muted">{subtitle}</p>', unsafe_allow_html=True)


def footer() -> None:
    st.divider()
    st.caption(DISCLAIMER)


def wait_for_api(timeout: float = 90) -> dict:
    deadline = time.monotonic() + timeout
    with st.spinner("Connecting to the scoring API..."):
        while True:
            try:
                return requests.get(f"{API}/api/health", timeout=5).json()
            except requests.RequestException:
                if time.monotonic() > deadline:
                    st.error(f"The scoring API at {API} is not reachable.")
                    st.stop()
                time.sleep(1.5)


def _raise(r: requests.Response) -> None:
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail")
        except ValueError:
            detail = r.text
        raise ApiError(f"{r.status_code}: {detail}")


class ApiError(RuntimeError):
    pass


def get(path: str, **params):
    r = requests.get(f"{API}{path}", params=params, timeout=60)
    _raise(r)
    return r.json()


def post(path: str, json: dict | None = None, files=None):
    r = requests.post(f"{API}{path}", json=json, files=files, timeout=120)
    _raise(r)
    return r.json()


@st.cache_data(ttl=600, show_spinner=False)
def cached(path: str):
    return get(path)


def badge(level: str) -> str:
    return f'<span class="badge" style="background:{LEVEL_COLORS.get(level, "#555")}">{level}</span>'


def money(v: float) -> str:
    return f"RM {v:,.2f}"


def reasons_chart(reasons: list[dict]) -> alt.Chart:
    df = pd.DataFrame(reasons)
    df["label"] = df["factor"] + " — " + df["detail"]
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("contribution:Q", title="Contribution to risk (log-odds)"),
            y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=520)),
            color=alt.Color("effect:N", scale=alt.Scale(domain=["raises risk", "lowers risk"], range=["#9B2C2C", "#2F6B4F"]),
                            legend=None),
            tooltip=["factor", "detail", alt.Tooltip("contribution:Q", format="+.3f")],
        )
        .properties(height=36 * len(df) + 40)
    )


def result_card(res: dict) -> None:
    """Risk score, level and explanation for one scored transaction."""
    c1, c2, c3 = st.columns([1, 1, 2])
    c1.metric("Risk score", f"{res['risk_score']:.1f} / 100")
    c2.markdown("**Risk level**")
    c2.markdown(badge(res["risk_level"]), unsafe_allow_html=True)
    route = {"High": "Opened as a review alert (priority).", "Medium": "Opened as a review alert.",
             "Low": "No alert; the payment proceeds under normal monitoring."}[res["risk_level"]]
    c3.markdown(f"**Routing**  \n{route}")
    st.markdown(
        f"`{res['transaction_id']}` · {res['customer_id']} → {res['beneficiary_id']} · {money(res['amount_myr'])} · "
        f"{str(res['channel']).replace('_', ' ')} · {res['timestamp']}"
    )
    label = res.get("synthetic_label")
    if label:
        text = f"fraud ({label['scenario'].replace('_', ' ')})" if label["is_fraud"] else "legitimate"
        st.caption(f"Synthetic ground truth: **{text}**. Shown only because the data is generated; the model never sees it.")
    st.subheader("Why this score", divider="gray")
    st.altair_chart(reasons_chart(res["reasons"]), use_container_width=True, theme=None)
    st.caption(
        "Red bars raise the risk, green bars lower it. Each bar is an exact TreeSHAP contribution from the XGBoost model: "
        "together with the base rate they sum to the "
        "model's output for this transaction. Explanations describe the model, not proof of fraud."
    )
    if res.get("features"):
        with st.expander("Model inputs (engineered features)"):
            st.dataframe(pd.DataFrame([res["features"]]).T.rename(columns={0: "value"}), use_container_width=True)
