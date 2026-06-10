from __future__ import annotations

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
DB_PATH = DATA_DIR / "credit_scoring.db"
UPLOAD_DIR = DATA_DIR / "uploads"
CLEANED_DIR = DATA_DIR / "cleaned"
REPORT_DIR = DATA_DIR / "reports"

MODEL_PATH = MODEL_DIR / "best_credit_model.joblib"
METRICS_PATH = MODEL_DIR / "model_metrics.json"
FEATURE_COLUMNS_PATH = MODEL_DIR / "feature_columns.json"

APP_NAME = "Credit Scoring Intelligence"
RISK_LABELS = ["High Risk", "Medium Risk", "Low Risk"]
SCORE_MIN = 300
SCORE_MAX = 850
DEFAULT_ADMIN_EMAIL = "admin@creditscoring.local"
DEFAULT_ADMIN_PASSWORD = "Admin@12345"

NUMERIC_INPUT_FEATURES = [
    "age",
    "income",
    "debt",
    "credit_cards",
    "payment_history",
    "credit_utilization",
    "loan_amount",
    "employment_length",
    "savings",
]

ENGINEERED_FEATURES = [
    "debt_to_income_ratio",
    "credit_utilization_ratio",
    "loan_to_income_ratio",
    "savings_ratio",
]

TARGET_COLUMN = "risk_category"

for directory in [DATA_DIR, MODEL_DIR, ASSETS_DIR, UPLOAD_DIR, CLEANED_DIR, REPORT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)
