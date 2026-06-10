from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.database import Database
from utils.model_trainer import ModelTrainer
from utils.ui import apply_theme, require_auth


st.set_page_config(page_title="Dashboard", layout="wide")
apply_theme()
user = require_auth()
db = Database()

st.title("Dashboard")
predictions = db.list_predictions()
metrics = ModelTrainer.load_metrics()

total_predictions = len(predictions)
average_score = float(predictions["credit_score"].mean()) if total_predictions else 0.0
accuracy = float(metrics["accuracy"].max()) if not metrics.empty else 0.0
roc_auc = float(metrics["roc_auc"].max()) if not metrics.empty else 0.0

cols = st.columns(4)
cols[0].metric("Total Predictions", f"{total_predictions:,}")
cols[1].metric("Average Credit Score", f"{average_score:.0f}")
cols[2].metric("Model Accuracy", f"{accuracy:.2%}")
cols[3].metric("ROC-AUC", f"{roc_auc:.2%}")

left, right = st.columns(2)
with left:
    if not predictions.empty:
        counts = predictions["risk_category"].value_counts().reset_index()
        counts.columns = ["risk_category", "count"]
        st.plotly_chart(
            px.pie(counts, names="risk_category", values="count", title="Risk Distribution"),
            use_container_width=True,
        )
    else:
        st.info("No predictions have been logged yet.")

with right:
    if not predictions.empty:
        trend = predictions.copy()
        trend["created_at"] = pd.to_datetime(trend["created_at"])
        st.plotly_chart(
            px.line(
                trend.sort_values("created_at"),
                x="created_at",
                y="credit_score",
                color="risk_category",
                title="Credit Score Trend",
            ),
            use_container_width=True,
        )
    elif not metrics.empty:
        st.plotly_chart(
            px.bar(metrics, x="model", y=["accuracy", "f1", "roc_auc"], barmode="group"),
            use_container_width=True,
        )

if not metrics.empty:
    st.subheader("Model Comparison")
    st.dataframe(metrics, use_container_width=True)
