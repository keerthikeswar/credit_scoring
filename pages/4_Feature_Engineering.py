from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.feature_engineering import FeatureEngineer
from utils.ui import apply_theme, require_auth


st.set_page_config(page_title="Feature Engineering", layout="wide")
apply_theme()
require_auth()
st.title("Feature Engineering")

uploaded = st.file_uploader("Upload CSV", type=["csv"])
df = st.session_state.get("cleaned_dataset")
if uploaded:
    df = pd.read_csv(uploaded)

if df is None:
    st.info("Upload or clean a dataset first.")
    st.stop()

engineered, report = FeatureEngineer().transform(df)
st.session_state.engineered_dataset = engineered

st.subheader("Engineered Features")
st.dataframe(
    engineered[
        [c for c in engineered.columns if c in report.engineered_features]
    ].head(100),
    use_container_width=True,
)
st.subheader("Feature Engineering Report")
st.json(report.__dict__)
st.download_button(
    "Download Engineered Dataset",
    engineered.to_csv(index=False).encode("utf-8"),
    "engineered_credit_dataset.csv",
    "text/csv",
)
