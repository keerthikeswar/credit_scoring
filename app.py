from __future__ import annotations

import logging

import streamlit as st

from config import APP_NAME
from utils.auth import AuthService
from utils.database import Database
from utils.ui import apply_theme, require_auth, sidebar_user_box


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    st.set_page_config(
        page_title=APP_NAME,
        page_icon="💳",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_theme()

    db = Database()
    db.initialize()
    auth = AuthService(db)
    auth.ensure_default_admin()

    st.title(APP_NAME)
    st.caption("Risk classification, explainability, and portfolio analytics.")

    if "user" not in st.session_state:
        st.session_state.user = None

    if st.session_state.user:
        sidebar_user_box(auth)
        require_auth()
        st.success(
            "Use the page navigation to open Dashboard, Dataset, EDA, Training, "
            "Prediction, Explainability, Reports, or Admin."
        )
        st.info("Start with Dataset or Machine Learning if no trained model exists.")
        return

    tab_login, tab_signup = st.tabs(["Login", "Signup"])
    with tab_login:
        with st.form("login_form"):
            email = st.text_input("Email", value="admin@creditscoring.local")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login", use_container_width=True)
        if submitted:
            user = auth.login(email=email, password=password)
            if user:
                st.session_state.user = user
                st.rerun()
            st.error("Invalid email or password.")

    with tab_signup:
        with st.form("signup_form"):
            name = st.text_input("Full name")
            email = st.text_input("Email address")
            password = st.text_input("Password", type="password")
            confirm = st.text_input("Confirm password", type="password")
            submitted = st.form_submit_button("Create account", use_container_width=True)
        if submitted:
            if password != confirm:
                st.error("Passwords do not match.")
            else:
                try:
                    auth.signup(name=name, email=email, password=password)
                    st.success("Account created. You can log in now.")
                except ValueError as exc:
                    st.error(str(exc))


if __name__ == "__main__":
    main()
