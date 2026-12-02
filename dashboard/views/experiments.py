"""Experiment tracking: runs logged to MLflow by the training pipeline."""

import altair as alt
import pandas as pd
import streamlit as st
from common import cached, footer, setup

setup("Experiments",
      "Every training run is logged to MLflow (parameters, validation metrics, train time; the selected run also "
      "logs test metrics and the model artifact). This page shows the exported run table.")

runs = pd.DataFrame(cached("/api/model/experiments"))
if runs.empty:
    st.info("No experiment export found. Run `python -m training.train` to create one.")
    st.stop()

runs = runs.rename(columns={"tags.mlflow.runName": "run"})
metric_cols = [c for c in runs.columns if c.startswith("metrics.")]
param_cols = [c for c in runs.columns if c.startswith("params.")]
candidates = runs[runs["metrics.val_pr_auc"].notna()].copy()

st.subheader("Validation PR-AUC by run", divider="gray")
st.altair_chart(alt.Chart(candidates).mark_bar(color="#254A78").encode(
    x=alt.X("metrics.val_pr_auc:Q", title="Validation PR-AUC", scale=alt.Scale(zero=False)),
    y=alt.Y("run:N", sort="-x", title=None),
    tooltip=["run", alt.Tooltip("metrics.val_pr_auc:Q", format=".4f"), alt.Tooltip("metrics.val_roc_auc:Q", format=".4f"),
             alt.Tooltip("metrics.train_seconds:Q", format=".2f")],
).properties(height=240), use_container_width=True, theme=None)

st.subheader("Runs", divider="gray")
show = runs[["run", "start_time", *sorted(metric_cols), *sorted(param_cols)]].copy()
show.columns = [c.replace("metrics.", "").replace("params.", "param: ") for c in show.columns]
st.dataframe(show, hide_index=True, use_container_width=True)
st.caption("Reproduce locally: `pip install -r requirements-train.txt`, `python -m training.train`, then `mlflow ui` "
           "and open http://127.0.0.1:5000.")
footer()
