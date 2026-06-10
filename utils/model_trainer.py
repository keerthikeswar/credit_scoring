from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier

from config import FEATURE_COLUMNS_PATH, METRICS_PATH, MODEL_PATH, RISK_LABELS, TARGET_COLUMN
from utils.feature_engineering import FeatureEngineer

logger = logging.getLogger(__name__)


class LabelEncodedClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def fit(self, x: Any, y: Any) -> "LabelEncodedClassifier":
        self.label_encoder_ = LabelEncoder()
        encoded_y = self.label_encoder_.fit_transform(y)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(x, encoded_y)
        self.classes_ = self.label_encoder_.classes_
        return self

    def predict(self, x: Any) -> np.ndarray:
        encoded = self.estimator_.predict(x)
        return self.label_encoder_.inverse_transform(encoded.astype(int))

    def predict_proba(self, x: Any) -> np.ndarray:
        return self.estimator_.predict_proba(x)


@dataclass
class TrainingResult:
    best_model_name: str
    metrics: pd.DataFrame
    test_accuracy: float
    test_roc_auc: float


class ModelTrainer:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = model_path
        self.feature_engineer = FeatureEngineer()

    @staticmethod
    def available_models() -> dict[str, Any]:
        models: dict[str, Any] = {
            "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
            "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42, class_weight="balanced"),
            "Random Forest": RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced"),
            "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        }
        try:
            from xgboost import XGBClassifier

            models["XGBoost"] = LabelEncodedClassifier(
                XGBClassifier(
                    n_estimators=250,
                    learning_rate=0.05,
                    max_depth=4,
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    random_state=42,
                )
            )
        except Exception as exc:  # pragma: no cover - optional dependency
            logger.warning("XGBoost unavailable: %s", exc)
        return models

    def train(self, df: pd.DataFrame, target_column: str = TARGET_COLUMN) -> TrainingResult:
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' is required.")

        engineered, _ = self.feature_engineer.transform(df)
        y = engineered[target_column].astype(str)
        x = engineered.drop(columns=[target_column, "default", "credit_score"], errors="ignore")
        feature_columns = list(x.columns)

        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.2, random_state=42, stratify=y
        )
        numeric_cols = x.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = [c for c in x.columns if c not in numeric_cols]

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), numeric_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ]
        )

        results: list[dict[str, Any]] = []
        best_pipeline: Pipeline | None = None
        best_name = ""
        best_score = -1.0

        for name, estimator in self.available_models().items():
            pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
            pipeline.fit(x_train, y_train)
            pred = pipeline.predict(x_test)
            proba = pipeline.predict_proba(x_test) if hasattr(pipeline, "predict_proba") else None
            roc_auc = self._roc_auc(y_test, proba, pipeline.classes_)
            row = {
                "model": name,
                "accuracy": accuracy_score(y_test, pred),
                "precision": precision_score(y_test, pred, average="weighted", zero_division=0),
                "recall": recall_score(y_test, pred, average="weighted", zero_division=0),
                "f1": f1_score(y_test, pred, average="weighted", zero_division=0),
                "roc_auc": roc_auc,
            }
            results.append(row)
            score = float(row["roc_auc"] if not np.isnan(row["roc_auc"]) else row["f1"])
            if score > best_score:
                best_score = score
                best_name = name
                best_pipeline = pipeline

        if best_pipeline is None:
            raise RuntimeError("No model could be trained.")

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipeline, self.model_path)
        metrics = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
        METRICS_PATH.write_text(metrics.to_json(orient="records", indent=2), encoding="utf-8")
        FEATURE_COLUMNS_PATH.write_text(json.dumps(feature_columns, indent=2), encoding="utf-8")

        best_row = metrics.loc[metrics["model"] == best_name].iloc[0]
        return TrainingResult(
            best_model_name=best_name,
            metrics=metrics,
            test_accuracy=float(best_row["accuracy"]),
            test_roc_auc=float(best_row["roc_auc"]),
        )

    @staticmethod
    def _roc_auc(y_true: pd.Series, proba: np.ndarray | None, classes: np.ndarray) -> float:
        if proba is None:
            return float("nan")
        try:
            y_bin = label_binarize(y_true, classes=classes)
            if y_bin.shape[1] == 1:
                return roc_auc_score(y_true, proba[:, 1])
            return roc_auc_score(y_bin, proba, average="weighted", multi_class="ovr")
        except Exception:
            return float("nan")

    @staticmethod
    def load_metrics() -> pd.DataFrame:
        if not METRICS_PATH.exists():
            return pd.DataFrame()
        return pd.read_json(METRICS_PATH)
