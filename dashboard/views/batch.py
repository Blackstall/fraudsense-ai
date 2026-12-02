"""Upload a CSV of payments, score them all and download the results."""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from common import LEVEL_SCALE, ApiError, footer, post, setup

SAMPLES = Path(__file__).resolve().parents[2] / "data" / "samples"

setup("Batch analysis", "Score up to 5,000 payments from a CSV file. Medium and High results open review alerts.")

with st.expander("CSV format and demo files", expanded=True):
    st.markdown(
        "Required columns: `transaction_id, timestamp, customer_id, amount_myr, channel, beneficiary_id`. "
        "Optional: `customer_account_age_days, beneficiary_account_age_days` (derived from history when the customer "
        "or beneficiary is known), `beneficiary_bank`. Label columns are dropped before scoring."
    )
    c1, c2 = st.columns(2)
    for col, name, text in (
        (c1, "demo_batch.csv", "250 held-out June payments (fraud enriched to 20 for the demo)"),
        (c2, "demo_batch_shifted.csv", "The same payments with amounts x4 at night, to trigger drift monitoring"),
    ):
        path = SAMPLES / name
        if path.exists():
            col.download_button(f"Download {name}", path.read_bytes(), name, "text/csv")
            col.caption(text)

upload = st.file_uploader("Upload CSV", type=["csv"])
use_demo = st.button("Or score demo_batch.csv now")
content, name = (upload.getvalue(), upload.name) if upload else (None, None)
demo = st.query_params.get("demo")  # deep link: ?demo=1 or ?demo=shifted
if use_demo or demo:
    name = "demo_batch_shifted.csv" if demo == "shifted" else "demo_batch.csv"
    if (SAMPLES / name).exists():
        content = (SAMPLES / name).read_bytes()

if content:
    try:
        with st.spinner(f"Scoring {name}..."):
            res = post("/api/score/batch", files={"file": (name, content, "text/csv")})
    except ApiError as e:
        st.error(str(e))
        st.stop()
    s = res["summary"]
    by = {k: s["by_level"].get(k, 0) for k in ("Low", "Medium", "High")}
    k = st.columns(4)
    k[0].metric("Payments scored", f"{s['rows']:,}")
    k[1].metric("High", by["High"])
    k[2].metric("Medium", by["Medium"])
    k[3].metric("New review alerts", s["alerts_opened"], help="Payments already in the queue are not duplicated")

    rows = pd.DataFrame(res["results"])
    rows["top_factor"] = rows["reasons"].map(lambda r: f"{r[0]['factor']}: {r[0]['detail']}" if r else "")
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Risk levels", divider="gray")
        lv = pd.DataFrame({"level": list(by), "payments": list(by.values())})
        st.altair_chart(alt.Chart(lv).mark_bar().encode(
            x=alt.X("level:N", sort=["Low", "Medium", "High"], title=None), y="payments:Q",
            color=alt.Color("level:N", scale=LEVEL_SCALE, legend=None), tooltip=["level", "payments"],
        ).properties(height=260), use_container_width=True, theme=None)
    with right:
        st.subheader("Score distribution", divider="gray")
        st.altair_chart(alt.Chart(rows).mark_bar(color="#254A78").encode(
            x=alt.X("risk_score:Q", bin=alt.Bin(step=5), title="Risk score"), y=alt.Y("count():Q", title="Payments"),
        ).properties(height=260), use_container_width=True, theme=None)

    st.subheader("Results (highest risk first)", divider="gray")
    table = rows.sort_values("risk_score", ascending=False)[
        ["transaction_id", "customer_id", "amount_myr", "channel", "beneficiary_id", "risk_score", "risk_level", "top_factor"]]
    st.dataframe(table, hide_index=True, use_container_width=True, height=420,
                 column_config={"risk_score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%.1f"),
                                "amount_myr": st.column_config.NumberColumn("Amount (RM)", format="%.2f")})
    st.download_button("Download results CSV", table.to_csv(index=False).encode(), f"scored_{name}", "text/csv")
footer()
