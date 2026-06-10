from __future__ import annotations

import re
from typing import Any

import bcrypt

from config import DEFAULT_ADMIN_EMAIL, DEFAULT_ADMIN_PASSWORD
from utils.database import Database


class AuthService:
    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def hash_password(password: str) -> str:
        return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")

    @staticmethod
    def verify_password(password: str, password_hash: str) -> bool:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))

    def ensure_default_admin(self) -> None:
        if not self.db.get_user_by_email(DEFAULT_ADMIN_EMAIL):
            self.db.create_user(
                name="System Administrator",
                email=DEFAULT_ADMIN_EMAIL,
                password_hash=self.hash_password(DEFAULT_ADMIN_PASSWORD),
                role="admin",
            )

    def signup(self, name: str, email: str, password: str, role: str = "user") -> int:
        name = name.strip()
        email = email.lower().strip()
        if not name:
            raise ValueError("Name is required.")
        if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
            raise ValueError("Enter a valid email address.")
        if len(password) < 8:
            raise ValueError("Password must be at least 8 characters.")
        if role not in {"admin", "user"}:
            raise ValueError("Invalid role.")
        if self.db.get_user_by_email(email):
            raise ValueError("Email is already registered.")
        return self.db.create_user(name, email, self.hash_password(password), role)

    def login(self, email: str, password: str) -> dict[str, Any] | None:
        user = self.db.get_user_by_email(email)
        if user and self.verify_password(password, user["password_hash"]):
            return {
                "id": user["id"],
                "name": user["name"],
                "email": user["email"],
                "role": user["role"],
            }
        return None

    @staticmethod
    def logout() -> None:
        import streamlit as st

        st.session_state.user = None
