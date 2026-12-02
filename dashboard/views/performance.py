"""Model performance on the held-out test month: curves, confusion matrices, thresholds, per-scenario recall."""

import altair as alt
import pandas as pd
import streamlit as st
from common import cached, footer, setup

setup("Model performance",
      "Measured once on the held-out test month (June 2026). Model choice and thresholds used the validation month (May).")

card = cached("/api/model")
m = cached("/api/model/metrics")
t = m["test"]

k = st.columns(5)
k[0].metric("Model", m["selected_model"].replace("_", " "))
k[1].metric("PR-AUC (test)", f"{t['pr_auc']:.3f}", help="Average precision; the main metric for rare-event detection")
k[2].metric("ROC-AUC (test)", f"{t['roc_auc']:.4f}")
k[3].metric("High: precision / recall", f"{t['at_high']['precision']:.2f} / {t['at_high']['recall']:.2f}")
k[4].metric("Medium+: precision / recall", f"{t['at_medium']['precision']:.2f} / {t['at_medium']['recall']:.2f}")


def confusion(cm: dict, title: str) -> alt.Chart:
    df = pd.DataFrame([
        {"actual": "Fraud", "predicted": "Alert", "n": cm["tp"]}, {"actual": "Fraud", "predicted": "No alert", "n": cm["fn"]},
        {"actual": "Legitimate", "predicted": "Alert", "n": cm["fp"]}, {"actual": "Legitimate", "predicted": "No alert", "n": cm["tn"]},
    ])
    base = alt.Chart(df).encode(
        x=alt.X("predicted:N", title="Model decision", sort=["Alert", "No alert"], axis=alt.Axis(labelAngle=0, orient="top")),
        y=alt.Y("actual:N", title="Synthetic truth", sort=["Fraud", "Legitimate"], axis=alt.Axis(labelAngle=0)))
    heat = base.mark_rect().encode(color=alt.Color("n:Q", scale=alt.Scale(type="log", scheme="blues"), legend=None))
    text = base.mark_text(fontSize=16, fontWeight="bold").encode(
        text=alt.Text("n:Q", format=","), color=alt.condition("datum.n > 500", alt.value("white"), alt.value("#1b2a3a")))
    return (heat + text).properties(height=170)


st.subheader("Confusion matrices at the operating thresholds", divider="gray")
th = m["thresholds"]
c1, c2 = st.columns(2)
c1.markdown(f"**Medium or High** (risk score >= {th['medium'] * 100:.1f}): everything sent to review")
c1.altair_chart(confusion(t["at_medium"]["confusion_matrix"], ""), use_container_width=True, theme=None)
c2.markdown(f"**High only** (risk score >= {th['high'] * 100:.1f}): priority alerts")
c2.altair_chart(confusion(t["at_high"]["confusion_matrix"], ""), use_container_width=True, theme=None)
st.caption(f"Threshold policy (validation month): High = {m['threshold_policy']['high']}; "
           f"Medium = {m['threshold_policy']['medium']}.")

st.subheader("What-if: choose a different alert threshold", divider="gray")
sweep = pd.DataFrame(t["threshold_sweep"])
choice = st.select_slider("Alert when risk score is at least", options=list((sweep["threshold"] * 100).round(1)),
                          value=float(round(sweep["threshold"].iloc[(sweep["threshold"] - th["medium"]).abs().argmin()] * 100, 1)))
row = sweep.iloc[((sweep["threshold"] * 100).round(1) - choice).abs().argmin()]
k = st.columns(5)
k[0].metric("Alerts to review", f"{int(row['alerts']):,}")
k[1].metric("Fraud caught", f"{int(row['tp'])} of {int(row['tp'] + row['fn'])}")
k[2].metric("False alerts", f"{int(row['fp']):,}")
k[3].metric("Precision", f"{row['precision']:.2f}")
k[4].metric("Recall", f"{row['recall']:.2f}")
long = sweep.assign(score=sweep["threshold"] * 100).melt(id_vars="score", value_vars=["precision", "recall"], var_name="metric")
rule = alt.Chart(pd.DataFrame({"score": [choice]})).mark_rule(color="#9B2C2C", strokeDash=[4, 3]).encode(x="score:Q")
st.altair_chart((alt.Chart(long).mark_line(point=False).encode(
    x=alt.X("score:Q", title="Threshold (risk score)"), y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[0, 1])),
    color=alt.Color("metric:N", scale=alt.Scale(range=["#254A78", "#8A5A12"]), legend=alt.Legend(orient="bottom", title=None)),
) + rule).properties(height=260), use_container_width=True, theme=None)

c1, c2 = st.columns(2)
with c1:
    st.subheader("Precision-recall curve", divider="gray")
    pr = pd.DataFrame(t["curves"]["pr"], columns=["recall", "precision"])
    st.altair_chart(alt.Chart(pr).mark_line(color="#254A78").encode(
        x=alt.X("recall:Q", scale=alt.Scale(domain=[0, 1])), y=alt.Y("precision:Q", scale=alt.Scale(domain=[0, 1])),
    ).properties(height=280), use_container_width=True, theme=None)
with c2:
    st.subheader("Score distribution by class", divider="gray")
    h = t["score_histogram"]
    hist = pd.DataFrame({"bin": [f"{e * 100:.0f}" for e in h["edges"][:-1]], "Legitimate": h["legitimate"], "Fraud": h["fraud"]})
    hist = hist.melt(id_vars="bin", var_name="class", value_name="payments")
    st.altair_chart(alt.Chart(hist[hist["payments"] > 0]).mark_bar(opacity=0.85).encode(
        x=alt.X("bin:O", title="Risk score bin (lower edge)", sort=None),
        y=alt.Y("payments:Q", scale=alt.Scale(type="symlog"), title="Payments (symlog scale)"),
        color=alt.Color("class:N", scale=alt.Scale(domain=["Legitimate", "Fraud"], range=["#A9B1BA", "#9B2C2C"]),
                        legend=alt.Legend(orient="bottom", title=None)),
        xOffset="class:N",
    ).properties(height=280), use_container_width=True, theme=None)

c1, c2 = st.columns(2)
with c1:
    st.subheader("Recall by fraud scenario", divider="gray")
    sc = pd.DataFrame(t["by_scenario"])
    sc["scenario"] = sc["fraud_scenario"].str.replace("_", " ")
    st.dataframe(sc[["scenario", "frauds", "caught_medium_or_high", "caught_high", "recall_medium_or_high"]],
                 hide_index=True, use_container_width=True,
                 column_config={"recall_medium_or_high": st.column_config.ProgressColumn("Recall (Medium+)", min_value=0, max_value=1, format="%.2f")})
    st.caption("Low-and-slow fraud is designed to look ordinary; most of it is missed. That limitation is deliberate and reported.")
with c2:
    st.subheader("Global feature influence", divider="gray")
    fi = pd.DataFrame(m["feature_importance"]).head(12)
    st.altair_chart(alt.Chart(fi).mark_bar(color="#254A78").encode(
        x=alt.X("mean_abs_contribution:Q", title="Mean |TreeSHAP contribution| (log-odds)"),
        y=alt.Y("feature:N", sort="-x", title=None),
    ).properties(height=320), use_container_width=True, theme=None)

st.subheader("Candidate models", divider="gray")
rows = [{"model": n.replace("_", " "), "val PR-AUC": r["valid"]["pr_auc"], "test PR-AUC": r["test"]["pr_auc"],
         "val ROC-AUC": r["valid"]["roc_auc"], "val Brier": r["valid"]["brier"], "train seconds": r["train_seconds"],
         "selected": n == m["selected_model"]} for n, r in m["candidates"].items()]
st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, use_container_width=True)
st.caption("Selection uses validation PR-AUC only; test figures are shown for transparency after selection.")

with st.expander("Data split"):
    st.dataframe(pd.DataFrame(m["split"]).T, use_container_width=True)
footer()
