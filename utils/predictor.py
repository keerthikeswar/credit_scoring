from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from config import MODEL_PATH, RISK_LABELS, SCORE_MAX, SCORE_MIN
from utils.feature_engineering import FeatureEngineer


@dataclass
class PredictionResult:
    credit_score: int
    risk_category: str
    approval_recommendation: str
    probability: float
    probabilities: dict[str, float]


class CreditPredictor:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError("Train a model before making predictions.")
        self.pipeline = joblib.load(model_path)
        self.feature_engineer = FeatureEngineer()

    def predict(self, inputs: dict[str, Any]) -> PredictionResult:
        frame, _ = self.feature_engineer.transform(pd.DataFrame([inputs]))
        proba = self.pipeline.predict_proba(frame)[0]
        classes = list(self.pipeline.classes_)
        probabilities = {cls: float(proba[idx]) for idx, cls in enumerate(classes)}
        risk_category = classes[int(np.argmax(proba))]
        low_risk_probability = probabilities.get("Low Risk", 0.0)
        high_risk_probability = probabilities.get("High Risk", 0.0)
        credit_score = int(round(SCORE_MIN + (SCORE_MAX - SCORE_MIN) * low_risk_probability))
        credit_score = int(np.clip(credit_score - 80 * high_risk_probability, SCORE_MIN, SCORE_MAX))
        recommendation = self._recommend(risk_category, credit_score)
        return PredictionResult(
            credit_score=credit_score,
            risk_category=risk_category,
            approval_recommendation=recommendation,
            probability=float(max(proba)),
            probabilities=probabilities,
        )

    @staticmethod
    def _recommend(risk_category: str, credit_score: int) -> str:
        if risk_category == "Low Risk" and credit_score >= 680:
            return "Approve"
        if risk_category == "Medium Risk" and credit_score >= 580:
            return "Manual Review"
        return "Decline"
