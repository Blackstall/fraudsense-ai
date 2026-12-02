"""FraudSense AI dashboard entry point: page configuration and navigation."""

import streamlit as st

st.set_page_config(page_title="FraudSense AI", page_icon=":material/shield:", layout="wide")

pages = [
    st.Page("views/overview.py", title="Overview", icon=":material/monitoring:", default=True),
    st.Page("views/analyse.py", title="Analyse transaction", icon=":material/search:"),
    st.Page("views/batch.py", title="Batch analysis", icon=":material/upload_file:"),
    st.Page("views/review.py", title="Review queue", icon=":material/fact_check:"),
    st.Page("views/performance.py", title="Model performance", icon=":material/insights:"),
    st.Page("views/experiments.py", title="Experiments", icon=":material/science:"),
    st.Page("views/monitoring.py", title="Monitoring", icon=":material/speed:"),
]
st.navigation(pages).run()
