"""Score and explain one transaction: pick a synthetic one or enter a new payment."""

from datetime import date, time

import streamlit as st
from common import ApiError, footer, get, money, post, result_card, setup

setup("Analyse a transaction",
      "Score one payment and see which factors moved the risk up or down.")

tab_pick, tab_new = st.tabs(["Pick a synthetic transaction", "Enter a new payment"])

with tab_pick:
    level = st.segmented_control("Show", ["High", "Medium", "Low"], default="High", key="pick_level")
    samples = get("/api/transactions", level=level or "High", limit=40)
    options = {
        s["transaction_id"]: f"{s['transaction_id']} · {s['customer_id']} · {money(s['amount_myr'])} · "
                             f"{s['channel'].replace('_', ' ')} · score {s['risk_score']:.1f}"
        for s in samples
    }
    wanted = st.query_params.get("tx")  # deep link: ?tx=TXN-0092333
    if wanted and wanted not in options:
        options = {wanted: f"{wanted} (from link)"} | options
    keys = list(options)
    chosen = st.selectbox("Transaction (June 2026, held-out test month)", keys, format_func=options.get,
                          index=keys.index(wanted) if wanted in keys else 0)
    if chosen:
        result_card(get(f"/api/transactions/{chosen}"))

with tab_new:
    st.markdown(
        "Enter a payment dated after the synthetic history (which ends 30 June 2026). The API rebuilds the customer's "
        "behavioural features (recent activity, usual amounts, known beneficiaries) from that history."
    )
    with st.form("new_payment"):
        c1, c2, c3 = st.columns(3)
        customer = c1.text_input("Customer ID", "CUST-00042", help="CUST-00001 to CUST-00300 exist in the history")
        amount = c2.number_input("Amount (RM)", min_value=1.0, max_value=50_000_000.0, value=185_000.0, step=1000.0)
        channel = c3.selectbox("Channel", ["mobile_app", "online_banking", "host_to_host", "branch"],
                               format_func=lambda c: c.replace("_", " "))
        c1, c2, c3 = st.columns(3)
        day = c1.date_input("Date", date(2026, 7, 1), min_value=date(2026, 7, 1), max_value=date(2026, 12, 31))
        at = c2.time_input("Time", time(2, 15))
        beneficiary = c3.text_input("Beneficiary ID", "BEN-NEW-001", help="An unseen ID is a first-time beneficiary")
        c1, c2 = st.columns(2)
        ben_age = c1.number_input("Beneficiary account age (days)", min_value=0, max_value=36_500, value=9,
                                  help="Required for beneficiaries not in the history")
        cust_age = c2.number_input("Customer account age (days, 0 = derive from history)", min_value=0,
                                   max_value=36_500, value=0)
        submitted = st.form_submit_button("Score payment", type="primary")
    if submitted:
        body = {
            "timestamp": f"{day.isoformat()}T{at.strftime('%H:%M:%S')}",
            "customer_id": customer.strip(),
            "amount_myr": amount,
            "channel": channel,
            "beneficiary_id": beneficiary.strip(),
            "beneficiary_account_age_days": int(ben_age),
            "customer_account_age_days": int(cust_age) or None,
        }
        try:
            result_card(post("/api/score", json=body))
        except ApiError as e:
            st.error(str(e))
footer()
