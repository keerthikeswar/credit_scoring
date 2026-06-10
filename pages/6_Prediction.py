from __future__ import annotations

import plotly.express as px
import streamlit as st

from utils.database import Database
from utils.predictor import CreditPredictor
from utils.ui import apply_theme, require_auth


st.set_page_config(page_title="Prediction", layout="wide")
apply_theme()
user = require_auth()
db = Database()

st.title("Prediction Module")
with st.form("prediction_form"):
    c1, c2, c3 = st.columns(3)
    age = c1.number_input("Age", 18, 90, 35)
    income = c2.number_input("Income", 0.0, 1_000_000.0, 75000.0, step=1000.0)
    debt = c3.number_input("Debt", 0.0, 1_000_000.0, 18000.0, step=1000.0)
    credit_cards = c1.number_input("Credit Cards", 0, 20, 3)
    payment_history = c2.slider("Payment History", 0, 100, 85)
    credit_utilization = c3.slider("Credit Utilization", 0, 100, 35)
    loan_amount = c1.number_input("Loan Amount", 0.0, 1_000_000.0, 25000.0, step=1000.0)
    employment_length = c2.number_input("Employment Length", 0.0, 50.0, 6.0, step=0.5)
    savings = c3.number_input("Savings", 0.0, 1_000_000.0, 15000.0, step=1000.0)
    submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

if submitted:
    inputs = {
        "age": age,
        "income": income,
        "debt": debt,
        "credit_cards": credit_cards,
        "payment_history": payment_history,
        "credit_utilization": credit_utilization,
        "loan_amount": loan_amount,
        "employment_length": employment_length,
        "savings": savings,
    }
    try:
        result = CreditPredictor().predict(inputs)
        db.log_prediction(
            user_id=user["id"],
            inputs=inputs,
            credit_score=result.credit_score,
            risk_category=result.risk_category,
            recommendation=result.approval_recommendation,
            probability=result.probability,
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Credit Score", result.credit_score)
        m2.metric("Risk Category", result.risk_category)
        m3.metric("Recommendation", result.approval_recommendation)
        m4.metric("Confidence", f"{result.probability:.2%}")
        prob_df = [{"risk": k, "probability": v} for k, v in result.probabilities.items()]
        st.plotly_chart(px.bar(prob_df, x="risk", y="probability", title="Prediction Probability"), use_container_width=True)
    except Exception as exc:
        st.error(str(exc))
