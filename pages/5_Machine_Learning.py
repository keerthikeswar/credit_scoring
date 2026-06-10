from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import MODEL_PATH, TARGET_COLUMN
from utils.model_trainer import ModelTrainer
from utils.ui import apply_theme, require_auth


st.set_page_config(page_title="Machine Learning", layout="wide")
apply_theme()
require_auth()
st.title("Machine Learning")

uploaded = st.file_uploader("Upload training CSV", type=["csv"])
df = st.session_state.get("engineered_dataset")
if df is None:
    df = st.session_state.get("cleaned_dataset")
if uploaded:
    df = pd.read_csv(uploaded)

if df is None:
    st.info("Upload a dataset containing `risk_category` or generate synthetic data first.")
    st.stop()

st.dataframe(df.head(50), use_container_width=True)
target = st.selectbox("Target column", df.columns, index=list(df.columns).index(TARGET_COLUMN) if TARGET_COLUMN in df.columns else 0)

if st.button("Train and Compare Models", type="primary"):
    try:
        result = ModelTrainer().train(df, target_column=target)
        st.success(f"Best model saved: {result.best_model_name}")
        st.caption(f"Model path: {MODEL_PATH}")
        st.dataframe(result.metrics, use_container_width=True)
        st.plotly_chart(
            px.bar(result.metrics, x="model", y=["accuracy", "precision", "recall", "f1", "roc_auc"], barmode="group"),
            use_container_width=True,
        )
    except Exception as exc:
        st.error(f"Training failed: {exc}")

metrics = ModelTrainer.load_metrics()
if not metrics.empty:
    st.subheader("Saved Metrics")
    st.dataframe(metrics, use_container_width=True)
