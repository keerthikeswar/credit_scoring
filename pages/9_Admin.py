from __future__ import annotations

import streamlit as st

from utils.database import Database
from utils.reports import ReportBuilder
from utils.ui import apply_theme, require_admin


st.set_page_config(page_title="Admin", layout="wide")
apply_theme()
require_admin()
db = Database()

st.title("Admin Panel")
users_tab, pred_tab, data_tab = st.tabs(["Users", "Predictions", "Datasets"])

with users_tab:
    users = db.list_users()
    st.dataframe(users, use_container_width=True)
    user_ids = users.loc[users["role"] != "admin", "id"].tolist()
    if user_ids:
        delete_id = st.selectbox("Delete non-admin user", user_ids)
        if st.button("Delete User", type="primary"):
            db.delete_user(int(delete_id))
            st.success("User deleted.")
            st.rerun()

with pred_tab:
    predictions = db.list_predictions()
    st.dataframe(predictions, use_container_width=True)
    if not predictions.empty:
        st.download_button(
            "Download Prediction Analytics",
            ReportBuilder.excel_bytes(predictions, "Predictions"),
            "prediction_analytics.xlsx",
        )

with data_tab:
    datasets = db.list_datasets()
    st.dataframe(datasets, use_container_width=True)
    if not datasets.empty:
        st.download_button(
            "Download Dataset Register",
            ReportBuilder.excel_bytes(datasets, "Datasets"),
            "dataset_register.xlsx",
        )
