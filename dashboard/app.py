"""A small READ-ONLY dashboard for the running API.

Start the API first (port 8001), then in another terminal:
    streamlit run dashboard/app.py

It only reads from the API. Rollback and reload stay on the command line or the
key-protected admin endpoints.
"""

import os

import pandas as pd
import streamlit as st

from mlops_engine import dashboard_data as dd

API_URL = os.environ.get("DASHBOARD_API_URL", dd.DEFAULT_API_URL)

st.set_page_config(page_title="MLOps Engine - NYC 311", layout="wide")
st.title("MLOps Engine: NYC 311 resolution-time predictor")
st.caption(
    f"Read-only view of the API at {API_URL}. Press Refresh to load the latest numbers."
)
st.button("Refresh")

snapshot = dd.load_snapshot(API_URL)

if dd.api_is_unreachable(snapshot):
    st.error(snapshot["errors"]["health"])
    st.write("Start the API first, then press Refresh:")
    st.code("python -m uvicorn mlops_engine.api.main:app --port 8001")
    st.stop()


def show(level: str, text: str) -> None:
    {"success": st.success, "info": st.info, "warning": st.warning, "error": st.error}[level](text)


def show_table(rows: list[dict], empty_text: str) -> None:
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.write(empty_text)


# ---- 1. Service health -----------------------------------------------------------------
st.header("1. Is the service healthy?")
health = snapshot["health"]
show(*dd.health_summary(health))
if health:
    cols = st.columns(4)
    cols[0].metric("Predictions served", health["total_predictions"])
    cols[1].metric("Uptime (minutes)", round(health["uptime_seconds"] / 60, 1))
    avg = health["avg_latency_ms"]
    p95 = health["p95_latency_ms"]
    cols[2].metric("Average latency (ms)", "-" if avg is None else avg)
    cols[3].metric("Slowest 5% latency (ms)", "-" if p95 is None else p95)
    st.caption("Latency is measured inside the API for recent predictions. It resets on restart.")

# ---- 2. Which model is live --------------------------------------------------------------
st.header("2. Which model is live?")
registry = snapshot["registry"]
if registry and registry.get("initialised"):
    st.metric("Live model version", registry["champion"])
    show_table(dd.version_rows(registry), "No versions yet.")
    st.caption(
        "Each ROC-AUC was measured on that version's own held-out test rows, so numbers "
        "from different versions are not directly comparable. Promotion decisions compare "
        "models on the same recent rows (see the events below)."
    )
    st.subheader("Recent promotions, rejections and rollbacks")
    show_table(dd.event_rows(registry), "No events yet.")
else:
    st.info("No model registry yet. Create one with: python -m mlops_engine.registry init")

# ---- 3. Drift ---------------------------------------------------------------------------
st.header("3. Do recent requests look like the training data?")
drift = snapshot["drift"]
show(*dd.drift_summary(drift))
rows = dd.psi_rows(drift)
if rows:
    chart = pd.DataFrame(rows).set_index("feature")["psi"]
    st.bar_chart(chart)
    show_table(rows, "")
    st.caption(
        f"PSI measures how much a feature's mix changed. Above {drift['threshold']} is flagged "
        "as drift. Drift is a warning to investigate, not proof the model got worse."
    )
st.subheader("Saved drift checks (newest first)")
show_table(dd.history_rows(snapshot["history"]), "No drift checks saved yet.")

other_errors = {k: v for k, v in snapshot["errors"].items() if k != "health"}
if other_errors:
    with st.expander("Some pages of the API could not be read"):
        for name, message in other_errors.items():
            st.write(f"{name}: {message}")
