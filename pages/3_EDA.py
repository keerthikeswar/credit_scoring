from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.ui import apply_theme, require_auth


st.set_page_config(page_title="EDA", layout="wide")
apply_theme()
require_auth()
st.title("Exploratory Data Analysis")

uploaded = st.file_uploader("Upload CSV for EDA", type=["csv"])
df = st.session_state.get("cleaned_dataset")
if uploaded:
    df = pd.read_csv(uploaded)

if df is None:
    st.info("Upload a CSV or clean a dataset first.")
    st.stop()

numeric_cols = df.select_dtypes(include="number").columns.tolist()
if not numeric_cols:
    st.warning("No numeric columns found.")
    st.stop()

col = st.selectbox("Numeric column", numeric_cols)
left, right = st.columns(2)
with left:
    st.plotly_chart(px.histogram(df, x=col, nbins=40, title=f"Histogram: {col}"), use_container_width=True)
with right:
    st.plotly_chart(px.box(df, y=col, points="outliers", title=f"Boxplot: {col}"), use_container_width=True)

st.subheader("Correlation Heatmap")
corr = df[numeric_cols].corr(numeric_only=True)
st.plotly_chart(px.imshow(corr, text_auto=".2f", aspect="auto"), use_container_width=True)

if {"income", "default"}.issubset(df.columns):
    st.plotly_chart(px.box(df, x="default", y="income", color="default", title="Income vs Default"), use_container_width=True)

if {"debt", "credit_score"}.issubset(df.columns):
    st.plotly_chart(
        px.scatter(df, x="debt", y="credit_score", color=df.get("risk_category"), title="Debt vs Credit Score"),
        use_container_width=True,
    )
