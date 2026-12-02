"""Human review workflow: work alerts, record decisions with a reason, everything audited."""

import pandas as pd
import streamlit as st
from common import ApiError, badge, footer, get, money, post, reasons_chart, setup

setup("Review queue",
      "Every Medium or High score becomes an alert for a person to decide. The model prioritises; it does not decide.")

STATUSES = {"open": "Open", "escalated": "Escalated", "confirmed_fraud": "Confirmed fraud",
            "false_positive": "False positive", "all": "All"}
status = st.segmented_control("Status", list(STATUSES), format_func=STATUSES.get, default="open")
alerts = get("/api/reviews", status=status or "open", limit=300)
if not alerts:
    st.success("No alerts with this status.")
    st.stop()

df = pd.DataFrame(alerts)
st.dataframe(
    df[["alert_id", "transaction_id", "risk_level", "risk_score", "customer_id", "amount_myr", "channel", "status", "source"]],
    hide_index=True, use_container_width=True, height=260,
    column_config={"risk_score": st.column_config.ProgressColumn("Risk score", min_value=0, max_value=100, format="%.1f"),
                   "amount_myr": st.column_config.NumberColumn("Amount (RM)", format="%.2f")},
)

labels = {a["alert_id"]: f"#{a['alert_id']} · {a['risk_level']} {a['risk_score']:.1f} · {a['customer_id']} · {money(a['amount_myr'])}"
          for a in alerts}
alert_id = st.selectbox("Work an alert", list(labels), format_func=labels.get)
a = next(x for x in alerts if x["alert_id"] == alert_id)

left, right = st.columns([3, 2])
with left:
    st.markdown(f"### Alert #{a['alert_id']} {badge(a['risk_level'])}", unsafe_allow_html=True)
    st.markdown(f"`{a['transaction_id']}` · {a['customer_id']} → {a['beneficiary_id']} · **{money(a['amount_myr'])}** · "
                f"{a['channel'].replace('_', ' ')} · {a['timestamp']}")
    st.altair_chart(reasons_chart(a["reasons"]), use_container_width=True, theme=None)
with right:
    st.markdown("### Decision")
    if a["status"] != "open":
        st.info(f"Current status: **{STATUSES[a['status']]}** by {a['reviewer']}: {a['note']}")
    with st.form(f"decide_{alert_id}"):
        decision = st.radio("Outcome", ["false_positive", "escalated", "confirmed_fraud"],
                            format_func=lambda d: {"false_positive": "Clear as false positive",
                                                   "escalated": "Escalate to investigations",
                                                   "confirmed_fraud": "Confirm fraud"}[d])
        reviewer = st.text_input("Reviewer", "analyst.demo")
        note = st.text_area("Reason (required, recorded in the audit log)", placeholder="e.g. Called the customer; supplier change verified")
        if st.form_submit_button("Record decision", type="primary"):
            try:
                post(f"/api/reviews/{alert_id}/decision", json={"decision": decision, "reviewer": reviewer, "note": note})
                st.success("Decision recorded.")
                st.rerun()
            except ApiError as e:
                st.error(str(e))
    st.caption("Decisions feed the Monitoring page (precision of reviewed alerts) and would become new training labels.")
footer()
