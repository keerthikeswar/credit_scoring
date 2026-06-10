from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.explainability import ShapExplainer
from utils.ui import apply_theme, require_auth


st.set_page_config(page_title="Explainable AI", layout="wide")
apply_theme()
require_auth()
st.title("Explainable AI")

uploaded = st.file_uploader("Upload representative CSV for SHAP", type=["csv"])
df = st.session_state.get("engineered_dataset")
if df is None:
    df = st.session_state.get("cleaned_dataset")
if uploaded:
    df = pd.read_csv(uploaded)

if df is None:
    st.info("Upload a dataset or reuse the current session dataset.")
    st.stop()

try:
    explainer = ShapExplainer()
    tab1, tab2, tab3 = st.tabs(["Feature Importance", "Summary Plot", "Waterfall Plot"])
    with tab1:
        st.pyplot(explainer.feature_importance_plot(df))
    with tab2:
        st.pyplot(explainer.summary_plot(df))
    with tab3:
        row_index = st.number_input("Prediction row", 0, max(len(df) - 1, 0), 0)
        st.pyplot(explainer.waterfall_plot(df, int(row_index)))
except Exception as exc:
    st.error(f"SHAP explanation failed: {exc}")
