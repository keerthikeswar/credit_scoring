# Credit Scoring Web Application

A production-ready Streamlit application for creditworthiness prediction, risk classification, explainability, analytics, and administrative monitoring.

## Features

- SQLite authentication with bcrypt password hashing
- Admin and user roles
- Dataset upload, preview, cleaning, duplicate removal, outlier capping, and download
- Interactive EDA with Plotly histograms, boxplots, correlation heatmap, and business charts
- Feature engineering for debt-to-income, utilization, loan-to-income, and savings ratios
- Model comparison for Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost
- Automatic best-model persistence with Joblib
- Credit score output from 300 to 850
- Low Risk, Medium Risk, and High Risk classification
- SHAP feature importance, summary, and waterfall explanations
- CSV, Excel, and PDF report downloads
- Admin panel for users, predictions, datasets, and analytics export

## Project Structure

```text
credit-scoring-app/
├── app.py
├── config.py
├── pages/
├── utils/
├── models/
├── data/
├── assets/
├── requirements.txt
├── runtime.txt
├── README.md
└── .gitignore
```

## Quick Start

```bash
cd credit-scoring-app
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python data/generate_synthetic_data.py
streamlit run app.py
```

Default admin account:

- Email: `admin@creditscoring.local`
- Password: `Admin@12345`

Change the default password after first login by replacing the generated admin record or creating a new admin account in the database.

## Training Workflow

1. Run `python data/generate_synthetic_data.py`.
2. Open the app with `streamlit run app.py`.
3. Log in as admin.
4. Go to **Dataset** and upload `data/synthetic_credit_data.csv`.
5. Clean the dataset.
6. Go to **Feature Engineering** and generate engineered features.
7. Go to **Machine Learning** and train models.
8. Use **Prediction** to score customers.

The best model is saved to `models/best_credit_model.joblib`. Metrics are saved to `models/model_metrics.json`.

## Expected Training Columns

The model expects these input fields:

- `age`
- `income`
- `debt`
- `credit_cards`
- `payment_history`
- `credit_utilization`
- `loan_amount`
- `employment_length`
- `savings`
- `risk_category`

The generator also includes `credit_score` and `default` for EDA. Training drops `default` automatically and uses `risk_category` as the default target.

## Streamlit Cloud Deployment

1. Push this folder to a GitHub repository.
2. In Streamlit Cloud, create a new app from the repository.
3. Set the main file path to `app.py`.
4. Ensure `requirements.txt` and `runtime.txt` are committed.
5. Deploy the app.
6. On first launch, the SQLite database and default admin user are created automatically.

For persistent production storage, replace local SQLite with a managed database. Streamlit Cloud local files can reset when the app is redeployed.

## Notes

- XGBoost is included in `requirements.txt`. If it is unavailable in a local environment, the app logs the issue and continues with the other models.
- SHAP can be computationally expensive. The explainability module samples the first 300 rows by default.
- The application uses modular services, type hints, logging, error handling, and PEP8-oriented structure.
