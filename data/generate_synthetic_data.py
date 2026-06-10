from __future__ import annotations

from pathlib import Path
import csv
import math
import random

try:
    import numpy as np
    import pandas as pd
except ModuleNotFoundError:  # Allows dataset generation before dependencies are installed.
    np = None
    pd = None


OUTPUT_PATH = Path(__file__).resolve().parent / "synthetic_credit_data.csv"


def generate_credit_dataset(records: int = 10_000, seed: int = 42):
    if np is None or pd is None:
        return generate_credit_rows(records=records, seed=seed)

    rng = np.random.default_rng(seed)
    age = rng.integers(18, 76, records)
    income = rng.lognormal(mean=11.0, sigma=0.55, size=records).clip(18_000, 350_000)
    employment_length = np.minimum(age - 18, rng.gamma(4, 2.5, records)).clip(0, 45)
    credit_cards = rng.poisson(3, records).clip(0, 14)
    debt = (income * rng.beta(2.2, 5.5, records) + rng.normal(0, 4_000, records)).clip(0, 250_000)
    loan_amount = (income * rng.beta(1.8, 4.5, records)).clip(1_000, 300_000)
    savings = (income * rng.beta(2.5, 5.0, records)).clip(0, 250_000)
    payment_history = (
        88
        + employment_length * 0.45
        - (debt / np.maximum(income, 1)) * 20
        + rng.normal(0, 10, records)
    ).clip(0, 100)
    credit_utilization = (
        20
        + (debt / np.maximum(income, 1)) * 55
        + credit_cards * 1.5
        + rng.normal(0, 12, records)
    ).clip(0, 100)

    debt_to_income = debt / np.maximum(income, 1)
    loan_to_income = loan_amount / np.maximum(income, 1)
    savings_ratio = savings / np.maximum(income, 1)
    latent_score = (
        0.34 * (payment_history / 100)
        + 0.22 * (1 - np.minimum(credit_utilization / 100, 1))
        + 0.18 * (1 - np.minimum(debt_to_income, 1))
        + 0.12 * np.minimum(savings_ratio, 1)
        + 0.08 * np.minimum(employment_length / 10, 1)
        + 0.06 * (income / 350_000)
        - 0.08 * np.minimum(loan_to_income, 1)
        + rng.normal(0, 0.05, records)
    )
    credit_score = (300 + 550 * latent_score).clip(300, 850).round().astype(int)
    risk_category = np.select(
        [credit_score >= 680, credit_score >= 580],
        ["Low Risk", "Medium Risk"],
        default="High Risk",
    )
    default_probability = 1 / (1 + np.exp((credit_score - 610) / 45))
    default = rng.binomial(1, default_probability)

    return pd.DataFrame(
        {
            "age": age,
            "income": income.round(2),
            "debt": debt.round(2),
            "credit_cards": credit_cards,
            "payment_history": payment_history.round(2),
            "credit_utilization": credit_utilization.round(2),
            "loan_amount": loan_amount.round(2),
            "employment_length": employment_length.round(1),
            "savings": savings.round(2),
            "credit_score": credit_score,
            "risk_category": risk_category,
            "default": default,
        }
    )


def generate_credit_rows(records: int = 10_000, seed: int = 42) -> list[dict[str, int | float | str]]:
    rng = random.Random(seed)
    rows: list[dict[str, int | float | str]] = []
    for _ in range(records):
        age = rng.randint(18, 75)
        income = min(max(rng.lognormvariate(11.0, 0.55), 18_000), 350_000)
        employment_length = min(max(rng.gammavariate(4, 2.5), 0), age - 18, 45)
        credit_cards = min(max(int(rng.expovariate(1 / 3)), 0), 14)
        debt = min(max(income * rng.betavariate(2.2, 5.5) + rng.gauss(0, 4_000), 0), 250_000)
        loan_amount = min(max(income * rng.betavariate(1.8, 4.5), 1_000), 300_000)
        savings = min(max(income * rng.betavariate(2.5, 5.0), 0), 250_000)
        payment_history = min(
            max(88 + employment_length * 0.45 - (debt / max(income, 1)) * 20 + rng.gauss(0, 10), 0),
            100,
        )
        credit_utilization = min(
            max(20 + (debt / max(income, 1)) * 55 + credit_cards * 1.5 + rng.gauss(0, 12), 0),
            100,
        )
        debt_to_income = debt / max(income, 1)
        loan_to_income = loan_amount / max(income, 1)
        savings_ratio = savings / max(income, 1)
        latent_score = (
            0.34 * (payment_history / 100)
            + 0.22 * (1 - min(credit_utilization / 100, 1))
            + 0.18 * (1 - min(debt_to_income, 1))
            + 0.12 * min(savings_ratio, 1)
            + 0.08 * min(employment_length / 10, 1)
            + 0.06 * (income / 350_000)
            - 0.08 * min(loan_to_income, 1)
            + rng.gauss(0, 0.05)
        )
        credit_score = int(round(min(max(300 + 550 * latent_score, 300), 850)))
        risk_category = "Low Risk" if credit_score >= 680 else "Medium Risk" if credit_score >= 580 else "High Risk"
        default_probability = 1 / (1 + math.exp((credit_score - 610) / 45))
        default = 1 if rng.random() < default_probability else 0
        rows.append(
            {
                "age": age,
                "income": round(income, 2),
                "debt": round(debt, 2),
                "credit_cards": credit_cards,
                "payment_history": round(payment_history, 2),
                "credit_utilization": round(credit_utilization, 2),
                "loan_amount": round(loan_amount, 2),
                "employment_length": round(employment_length, 1),
                "savings": round(savings, 2),
                "credit_score": credit_score,
                "risk_category": risk_category,
                "default": default,
            }
        )
    return rows


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = generate_credit_dataset()
    if pd is not None and hasattr(data, "to_csv"):
        data.to_csv(OUTPUT_PATH, index=False)
        count = len(data)
    else:
        with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0].keys()))
            writer.writeheader()
            writer.writerows(data)
        count = len(data)
    print(f"Generated {count:,} records at data/{OUTPUT_PATH.name}")


if __name__ == "__main__":
    main()
