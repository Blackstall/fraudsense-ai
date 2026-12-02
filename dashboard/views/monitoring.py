"""Operational monitoring: API traffic, scored volumes, human feedback, drift and the audit log."""

import altair as alt
import pandas as pd
import streamlit as st
from common import API, ApiError, footer, get, post, setup

setup("Monitoring",
      "Live view of the service. The same figures are exposed in Prometheus format at /metrics for Grafana.")

mon = get("/api/monitoring")
sc = mon["scored"]
k = st.columns(4)
k[0].metric("Transactions scored", f"{sum(sc['by_level'].values()):,}")
k[1].metric("Open alerts", sc["alerts_by_status"].get("open", 0))
k[2].metric("Reviewed alerts", mon["reviewed"])
k[3].metric("Precision of reviewed alerts", "n/a" if mon["review_precision"] is None else f"{mon['review_precision']:.2f}",
            help="Confirmed fraud / (confirmed fraud + false positive), from reviewer decisions")

c1, c2 = st.columns(2)
with c1:
    st.subheader("API requests", divider="gray")
    st.dataframe(pd.DataFrame(mon["requests"]), hide_index=True, use_container_width=True)
with c2:
    st.subheader("Scored by source", divider="gray")
    src = pd.DataFrame({"source": list(sc["by_source"]), "transactions": list(sc["by_source"].values())})
    st.altair_chart(alt.Chart(src).mark_bar(color="#254A78").encode(
        x="transactions:Q", y=alt.Y("source:N", sort="-x", title=None)).properties(height=180), use_container_width=True, theme=None)

st.subheader("Data drift (PSI vs training data)", divider="gray")
drift = mon["drift"]
st.caption(f"{drift['note']}. Computed over the latest {drift['rows']} scored transactions.")
if drift["features"]:
    d = pd.DataFrame(drift["features"])
    st.altair_chart(alt.Chart(d.head(15)).mark_bar().encode(
        x=alt.X("psi:Q", title="PSI"), y=alt.Y("feature:N", sort="-x", title=None),
        color=alt.Color("status:N", scale=alt.Scale(domain=["stable", "moderate", "significant"],
                                                    range=["#2F6B4F", "#8A5A12", "#9B2C2C"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["feature", alt.Tooltip("psi:Q", format=".3f"), "status"],
    ).properties(height=26 * min(15, len(d)) + 40), use_container_width=True, theme=None)
    st.caption("Try it: score demo_batch_shifted.csv on the Batch Analysis page, then return here.")

st.subheader("Audit log", divider="gray")
audit = pd.DataFrame(get("/api/audit", limit=50))
if not audit.empty:
    audit["detail"] = audit["detail"].map(lambda d: ", ".join(f"{k}={v}" for k, v in d.items()))
    st.dataframe(audit[["id", "at", "actor", "action", "subject", "detail"]], hide_index=True, use_container_width=True)
st.caption("Append-only: database triggers reject updates and deletes on the audit table.")

with st.expander("Reset demo"):
    st.write("Clears scored transactions, alerts and the audit log, then re-seeds the queue.")
    if st.button("Reset demo data"):
        try:
            post("/api/reset")
            st.success("Demo reset.")
            st.rerun()
        except ApiError as e:
            st.error(str(e))
st.caption(f"API: {API} · Prometheus metrics: {API}/metrics · OpenAPI docs: {API}/docs")
footer()
