"""
Shared data loaders and lightweight model helpers for Streamlit apps.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATE_COLUMN, OUTPUT_DIR, PROCESSED_DATA_FILE, RAW_DATA_FILE, TARGET  # noqa: E402


@st.cache_data
def load_data():
    if os.path.exists(PROCESSED_DATA_FILE):
        return pd.read_csv(PROCESSED_DATA_FILE, parse_dates=[DATE_COLUMN]), "processed"
    if os.path.exists(RAW_DATA_FILE):
        return pd.read_csv(RAW_DATA_FILE, parse_dates=[DATE_COLUMN]), "raw"
    return None, None


@st.cache_data
def load_model_metrics():
    metrics_path = os.path.join(OUTPUT_DIR, "model_comparison.csv")
    if os.path.exists(metrics_path):
        return pd.read_csv(metrics_path)
    return None


@st.cache_data
def run_quick_models(df):
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb

    from src.data_preprocessing import get_feature_sets, split_panel_by_date

    feature_sets, df_for_training, _ = get_feature_sets(df, normalize=False)
    train_df, test_df, split_date = split_panel_by_date(df_for_training)

    results = {}
    for tier_name, features in feature_sets.items():
        available = [f for f in features if f in df_for_training.columns]
        if not available:
            continue

        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_df[available].values)
        X_test = scaler.transform(test_df[available].values)
        y_train = train_df[TARGET].values
        y_test = test_df[TARGET].values

        lr = LinearRegression()
        lr.fit(X_train, y_train)
        lr_pred = lr.predict(X_test)

        xgb_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.05,
            random_state=42,
            verbosity=0,
        )
        xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        xgb_pred = xgb_model.predict(X_test)

        importance = pd.DataFrame(
            {"Feature": available, "Importance": xgb_model.feature_importances_}
        ).sort_values("Importance", ascending=False)
        importance_total = importance["Importance"].sum()
        if importance_total == 0:
            importance["Importance_Pct"] = 0.0
        else:
            importance["Importance_Pct"] = importance["Importance"] / importance_total * 100

        residuals = y_test - xgb_pred
        per_ticker = (
            pd.DataFrame(
                {
                    "Company": test_df["Company"].values,
                    "Date": test_df[DATE_COLUMN].values,
                    "Actual": y_test,
                    "LR_Prediction": lr_pred,
                    "XGB_Prediction": xgb_pred,
                    "XGB_Residual": residuals,
                }
            )
            .groupby("Company", as_index=False)
            .agg(
                Actual_Mean=("Actual", "mean"),
                XGB_Prediction_Mean=("XGB_Prediction", "mean"),
                Residual_Mean=("XGB_Residual", "mean"),
                Residual_Abs_Mean=("XGB_Residual", lambda x: np.abs(x).mean()),
                Observation_Count=("Actual", "size"),
            )
        )

        results[tier_name] = {
            "split_date": split_date,
            "y_test": y_test,
            "dates_test": test_df[DATE_COLUMN].values,
            "companies_test": test_df["Company"].values,
            "lr_pred": lr_pred,
            "xgb_pred": xgb_pred,
            "importance": importance,
            "features": available,
            "residual_frame": pd.DataFrame(
                {
                    "Company": test_df["Company"].values,
                    "Date": test_df[DATE_COLUMN].values,
                    "Actual": y_test,
                    "Linear_Regression": lr_pred,
                    "XGBoost": xgb_pred,
                    "Residual": residuals,
                }
            ),
            "per_ticker": per_ticker,
            "metrics": {
                "LR_RMSE": np.sqrt(mean_squared_error(y_test, lr_pred)),
                "LR_MAE": mean_absolute_error(y_test, lr_pred),
                "LR_R2": r2_score(y_test, lr_pred),
                "XGB_RMSE": np.sqrt(mean_squared_error(y_test, xgb_pred)),
                "XGB_MAE": mean_absolute_error(y_test, xgb_pred),
                "XGB_R2": r2_score(y_test, xgb_pred),
            },
        }

    return results
