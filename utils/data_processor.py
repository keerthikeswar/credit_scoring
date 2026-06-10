from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class CleaningReport:
    initial_rows: int
    final_rows: int
    duplicates_removed: int
    missing_values_filled: int
    outlier_cells_capped: int


class DataProcessor:
    def clean(self, df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
        frame = df.copy()
        initial_rows = len(frame)
        missing_before = int(frame.isna().sum().sum())

        duplicates = int(frame.duplicated().sum())
        frame = frame.drop_duplicates()

        numeric_cols = frame.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = [c for c in frame.columns if c not in numeric_cols]

        for col in numeric_cols:
            frame[col] = frame[col].fillna(frame[col].median())
        for col in categorical_cols:
            mode = frame[col].mode(dropna=True)
            fill_value = mode.iloc[0] if not mode.empty else "Unknown"
            frame[col] = frame[col].fillna(fill_value)

        outlier_cells = 0
        for col in numeric_cols:
            q1 = frame[col].quantile(0.25)
            q3 = frame[col].quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                continue
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_cells += int(((frame[col] < lower) | (frame[col] > upper)).sum())
            frame[col] = frame[col].clip(lower, upper)

        report = CleaningReport(
            initial_rows=initial_rows,
            final_rows=len(frame),
            duplicates_removed=duplicates,
            missing_values_filled=missing_before,
            outlier_cells_capped=outlier_cells,
        )
        return frame, report

    @staticmethod
    def detect_outliers(df: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, float | int | str]] = []
        for col in df.select_dtypes(include=[np.number]).columns:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            count = int(((df[col] < lower) | (df[col] > upper)).sum())
            rows.append({"column": col, "lower_bound": lower, "upper_bound": upper, "outliers": count})
        return pd.DataFrame(rows)
