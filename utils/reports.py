from __future__ import annotations

from io import BytesIO

import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


class ReportBuilder:
    @staticmethod
    def csv_bytes(df: pd.DataFrame) -> bytes:
        return df.to_csv(index=False).encode("utf-8")

    @staticmethod
    def excel_bytes(df: pd.DataFrame, sheet_name: str = "Report") -> bytes:
        output = BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name=sheet_name)
        return output.getvalue()

    @staticmethod
    def pdf_bytes(title: str, df: pd.DataFrame) -> bytes:
        output = BytesIO()
        pdf = canvas.Canvas(output, pagesize=letter)
        width, height = letter
        pdf.setFont("Helvetica-Bold", 14)
        pdf.drawString(40, height - 40, title)
        pdf.setFont("Helvetica", 8)
        y = height - 70
        cols = list(df.columns)[:6]
        pdf.drawString(40, y, " | ".join(cols))
        y -= 16
        for _, row in df.head(35).iterrows():
            line = " | ".join(str(row[col])[:22] for col in cols)
            pdf.drawString(40, y, line)
            y -= 14
            if y < 40:
                pdf.showPage()
                y = height - 40
                pdf.setFont("Helvetica", 8)
        pdf.save()
        return output.getvalue()
