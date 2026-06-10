from __future__ import annotations

import streamlit as st

from utils.database import Database
from utils.reports import ReportBuilder
from utils.ui import apply_theme, require_auth


st.set_page_config(page_title="Reports", layout="wide")
apply_theme()
require_auth()
st.title("Reports")

db = Database()
options = {
    "Predictions": db.list_predictions(),
    "Datasets": db.list_datasets(),
}
name = st.selectbox("Report", list(options))
df = options[name]
st.dataframe(df, use_container_width=True)

if df.empty:
    st.info("No rows available for export.")
else:
    c1, c2, c3 = st.columns(3)
    c1.download_button("Download CSV", ReportBuilder.csv_bytes(df), f"{name.lower()}_report.csv", "text/csv")
    c2.download_button(
        "Download Excel",
        ReportBuilder.excel_bytes(df, name),
        f"{name.lower()}_report.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    c3.download_button("Download PDF", ReportBuilder.pdf_bytes(name, df), f"{name.lower()}_report.pdf", "application/pdf")
