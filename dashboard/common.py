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
LEVEL_COLORS = {"Low": "#2f6f4f", "Medium": "#a15c00", "High": "#b42318"}
LEVEL_SCALE = alt.Scale(domain=list(LEVEL_COLORS), range=list(LEVEL_COLORS.values()))

CSS = """
<style>
  .block-container {padding-top: 2.2rem; max-width: 1280px;}
  h1 {font-size: 1.65rem !important; letter-spacing: -0.01em;}
  h2, h3 {letter-spacing: -0.01em;}
  [data-testid="stMetricValue"] {font-size: 1.55rem;}
  .badge {display:inline-block; padding:2px 10px; border-radius:999px; font-weight:600; font-size:0.85rem; color:#fff;}
  .synthetic {background:#eef2f7; color:#1f3b57; border:1px solid #c9d6e3; padding:2px 8px; border-radius:4px;
              font-size:0.75rem; font-weight:600; letter-spacing:0.02em;}
  .muted {color:#5b6675; font-size:0.9rem;}
</style>
"""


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
            color=alt.Color("effect:N", scale=alt.Scale(domain=["raises risk", "lowers risk"], range=["#b42318", "#2f6f4f"]),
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
    st.altair_chart(reasons_chart(res["reasons"]), use_container_width=True)
    st.caption(
        "Red bars raise the risk, green bars lower it. Each bar is an exact TreeSHAP contribution from the XGBoost model: "
        "together with the base rate they sum to the "
        "model's output for this transaction. Explanations describe the model, not proof of fraud."
    )
    if res.get("features"):
        with st.expander("Model inputs (engineered features)"):
            st.dataframe(pd.DataFrame([res["features"]]).T.rename(columns={0: "value"}), use_container_width=True)
