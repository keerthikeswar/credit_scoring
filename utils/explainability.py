from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap

from config import MODEL_PATH
from utils.feature_engineering import FeatureEngineer


class ShapExplainer:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError("Train a model before generating SHAP explanations.")
        self.pipeline = joblib.load(model_path)
        self.feature_engineer = FeatureEngineer()

    def transformed_sample(self, df: pd.DataFrame, limit: int = 300):
        engineered, _ = self.feature_engineer.transform(df)
        x = engineered.drop(columns=["risk_category", "default"], errors="ignore").head(limit)
        preprocessor = self.pipeline.named_steps["preprocessor"]
        model = self.pipeline.named_steps["model"]
        matrix = preprocessor.transform(x)
        names = preprocessor.get_feature_names_out()
        return matrix, names, model

    def feature_importance_plot(self, df: pd.DataFrame):
        matrix, names, model = self.transformed_sample(df)
        explainer = shap.Explainer(model, matrix, feature_names=names)
        values = explainer(matrix)
        plt.figure()
        shap.plots.bar(values, max_display=15, show=False)
        return plt.gcf()

    def summary_plot(self, df: pd.DataFrame):
        matrix, names, model = self.transformed_sample(df)
        explainer = shap.Explainer(model, matrix, feature_names=names)
        values = explainer(matrix)
        plt.figure()
        shap.summary_plot(values, matrix, feature_names=names, show=False, max_display=15)
        return plt.gcf()

    def waterfall_plot(self, df: pd.DataFrame, row_index: int = 0):
        matrix, names, model = self.transformed_sample(df, limit=max(row_index + 1, 50))
        explainer = shap.Explainer(model, matrix, feature_names=names)
        values = explainer(matrix)
        selected = values[row_index]
        if len(selected.shape) > 1:
            selected = selected[:, 0]
        plt.figure()
        shap.plots.waterfall(selected, max_display=15, show=False)
        return plt.gcf()
