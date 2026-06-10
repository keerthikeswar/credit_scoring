from __future__ import annotations

import streamlit as st

from utils.auth import AuthService


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
        div[data-testid="stMetricValue"] {font-size: 1.75rem;}
        .stButton > button {border-radius: 8px;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def require_auth() -> dict:
    user = st.session_state.get("user")
    if not user:
        st.warning("Please log in from the main page.")
        st.stop()
    return user


def require_admin() -> dict:
    user = require_auth()
    if user.get("role") != "admin":
        st.error("Admin access is required.")
        st.stop()
    return user


def sidebar_user_box(auth: AuthService | None = None) -> None:
    user = st.session_state.get("user")
    if not user:
        return
    with st.sidebar:
        st.write(f"Signed in as **{user['name']}**")
        st.caption(f"{user['email']} · {user['role']}")
        if st.button("Logout", use_container_width=True):
            if auth:
                auth.logout()
            else:
                st.session_state.user = None
            st.rerun()
