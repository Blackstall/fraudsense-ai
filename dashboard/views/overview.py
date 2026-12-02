"""FraudSense AI dashboard: transaction monitoring overview (entry page)."""

import altair as alt
import pandas as pd
import streamlit as st
from common import LEVEL_COLORS, cached, footer, get, setup

setup(
    "Transaction monitoring",
    "Held-out test month (June 2026) of synthetic corporate payments, scored by the model in service. "
    "Medium and High scores open alerts for human review; nothing is blocked automatically.",
)

ov = cached("/api/overview")
by = ov["by_level"]
k = st.columns(5)
k[0].metric("Transactions", f"{ov['transactions']:,}")
k[1].metric("Payment value", f"RM {ov['value_myr'] / 1e6:,.1f}m")
k[2].metric("Alerts (Medium + High)", f"{by['Medium'] + by['High']:,}", help="Scores at or above the Medium threshold")
k[3].metric("High risk", f"{by['High']:,}")
k[4].metric("Alert rate", f"{(by['Medium'] + by['High']) / ov['transactions']:.2%}")

daily = pd.DataFrame(ov["daily"])
daily["day"] = pd.to_datetime(daily["day"])
left, right = st.columns(2)
with left:
    st.subheader("Daily payments", divider="gray")
    st.altair_chart(
        alt.Chart(daily).mark_bar(color="#254A78").encode(
            x=alt.X("day:T", title=None), y=alt.Y("transactions:Q", title="Payments"),
            tooltip=["day:T", "transactions:Q", alt.Tooltip("value_myr:Q", format=",.0f", title="Value (RM)")],
        ).properties(height=260),
        use_container_width=True, theme=None)
with right:
    st.subheader("Daily alerts by risk level", divider="gray")
    long = daily.assign(Medium=daily["alerts"] - daily["high"], High=daily["high"])[["day", "Medium", "High"]].melt(
        id_vars="day", var_name="level", value_name="count")
    st.altair_chart(
        alt.Chart(long).mark_bar().encode(
            x=alt.X("day:T", title=None), y=alt.Y("count:Q", title="Alerts", stack=True),
            color=alt.Color("level:N", scale=alt.Scale(domain=["Medium", "High"], range=[LEVEL_COLORS["Medium"], LEVEL_COLORS["High"]]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["day:T", "level:N", alt.Tooltip("count:Q", title="alerts")],
        ).properties(height=260),
        use_container_width=True, theme=None)

left, right = st.columns(2)
with left:
    st.subheader("Alert rate by channel", divider="gray")
    ch = pd.DataFrame(ov["by_channel"])
    ch["alert_rate"] = ch["alerts"] / ch["transactions"]
    ch["channel"] = ch["channel"].str.replace("_", " ")
    st.altair_chart(
        alt.Chart(ch).mark_bar(color="#254A78").encode(
            x=alt.X("alert_rate:Q", axis=alt.Axis(format="%"), title="Share of payments alerted"),
            y=alt.Y("channel:N", sort="-x", title=None),
            tooltip=["channel", "transactions", "alerts", alt.Tooltip("alert_rate:Q", format=".2%")],
        ).properties(height=200),
        use_container_width=True, theme=None)
with right:
    st.subheader("Customers with most alerts", divider="gray")
    top = pd.DataFrame(ov["top_customers"]).rename(columns={
        "customer_id": "Customer", "alerts": "Alerts", "max_score": "Highest score", "value_myr": "Alerted value (RM)"})
    st.dataframe(top, hide_index=True, use_container_width=True,
                 column_config={"Alerted value (RM)": st.column_config.NumberColumn(format="%.2f")})

open_alerts = len(get("/api/reviews", status="open", limit=500))
st.info(f"**{open_alerts} alerts** are waiting in the review queue.", icon=":material/inbox:")
st.page_link("views/review.py", label="Open the review queue", icon=":material/arrow_forward:")
st.caption(
    f"Synthetic ground truth for this period: {ov['synthetic_frauds']} fraudulent payments "
    f"({ov['period']['from'][:10]} to {ov['period']['to'][:10]}). See Model Performance for how many were caught."
)
footer()
