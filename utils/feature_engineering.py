from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from config import ENGINEERED_FEATURES, NUMERIC_INPUT_FEATURES


@dataclass
class FeatureEngineeringReport:
    original_columns: list[str]
    final_columns: list[str]
    engineered_features: list[str]
    rows: int

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2)


class FeatureEngineer:
    def transform(self, df: pd.DataFrame) -> tuple[pd.DataFrame, FeatureEngineeringReport]:
        frame = df.copy()
        for col in NUMERIC_INPUT_FEATURES:
            if col not in frame.columns:
                frame[col] = 0.0
            frame[col] = pd.to_numeric(frame[col], errors="coerce")

        income = frame["income"].replace(0, np.nan)
        frame["debt_to_income_ratio"] = (frame["debt"] / income).fillna(0).clip(0, 5)
        frame["credit_utilization_ratio"] = (
            frame["credit_utilization"].astype(float).clip(0, 100) / 100
        )
        frame["loan_to_income_ratio"] = (frame["loan_amount"] / income).fillna(0).clip(0, 5)
        frame["savings_ratio"] = (frame["savings"] / income).fillna(0).clip(0, 5)

        report = FeatureEngineeringReport(
            original_columns=list(df.columns),
            final_columns=list(frame.columns),
            engineered_features=ENGINEERED_FEATURES,
            rows=len(frame),
        )
        return frame, report

    @staticmethod
    def single_record(inputs: dict[str, Any]) -> pd.DataFrame:
        df = pd.DataFrame([inputs])
        return FeatureEngineer().transform(df)[0]
