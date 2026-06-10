from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from config import CLEANED_DIR, UPLOAD_DIR
from utils.data_processor import DataProcessor
from utils.database import Database
from utils.reports import ReportBuilder
from utils.ui import apply_theme, require_auth


st.set_page_config(page_title="Dataset", layout="wide")
apply_theme()
user = require_auth()
db = Database()
processor = DataProcessor()

st.title("Dataset Module")
uploaded = st.file_uploader("Upload customer CSV", type=["csv"])

if uploaded:
    df = pd.read_csv(uploaded)
    st.subheader("Data Preview")
    st.dataframe(df.head(100), use_container_width=True)

    st.subheader("Data Quality")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Missing Cells", f"{int(df.isna().sum().sum()):,}")

    st.write("Outlier Detection")
    st.dataframe(processor.detect_outliers(df), use_container_width=True)

    if st.button("Clean Dataset", type="primary"):
        cleaned, report = processor.clean(df)
        timestamp = datetime.utcnow().strftime("%Y%m%d%H%M%S")
        raw_path = UPLOAD_DIR / f"{timestamp}_{uploaded.name}"
        cleaned_path = CLEANED_DIR / f"cleaned_{timestamp}_{uploaded.name}"
        df.to_csv(raw_path, index=False)
        cleaned.to_csv(cleaned_path, index=False)
        db.log_dataset(
            user_id=user["id"],
            original_filename=uploaded.name,
            stored_path=str(raw_path),
            cleaned_path=str(cleaned_path),
            rows_count=len(cleaned),
            columns_count=cleaned.shape[1],
        )
        st.session_state.cleaned_dataset = cleaned
        st.success("Dataset cleaned and registered.")
        st.json(report.__dict__)

if "cleaned_dataset" in st.session_state:
    cleaned_df = st.session_state.cleaned_dataset
    st.subheader("Cleaned Dataset")
    st.dataframe(cleaned_df.head(100), use_container_width=True)
    st.download_button(
        "Download Cleaned CSV",
        data=ReportBuilder.csv_bytes(cleaned_df),
        file_name="cleaned_credit_dataset.csv",
        mime="text/csv",
    )
