"""
Machine learning models for the London market panel dataset.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (  # noqa: E402
    DATE_COLUMN,
    ENTITY_COLUMN,
    LSTM_BATCH_SIZE,
    LSTM_EPOCHS,
    LSTM_SEQUENCE_LENGTH,
    LSTM_UNITS,
    TARGET,
    XGBOOST_PARAMS,
)
from src.data_preprocessing import split_panel_by_date  # noqa: E402


class StockPriceModels:
    """
    Container for all model variants across the configured feature tiers.
    """

    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.results = {}

    def train_linear_regression(self, X_train, y_train, X_test, y_test, model_name):
        print(f"\n  Training Linear Regression: {model_name}")
        model = LinearRegression()
        model.fit(X_train, y_train)

        return {
            "model": model,
            "y_pred_train": model.predict(X_train),
            "y_pred_test": model.predict(X_test),
            "y_train": np.asarray(y_train),
            "y_test": np.asarray(y_test),
            "algorithm": "Linear Regression",
            "feature_set": model_name,
        }

    def train_xgboost(self, X_train, y_train, X_test, y_test, model_name, feature_names=None):
        print(f"\n  Training XGBoost: {model_name}")

        model = xgb.XGBRegressor(**XGBOOST_PARAMS)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        return {
            "model": model,
            "y_pred_train": model.predict(X_train),
            "y_pred_test": model.predict(X_test),
            "y_train": np.asarray(y_train),
            "y_test": np.asarray(y_test),
            "algorithm": "XGBoost",
            "feature_set": model_name,
            "feature_names": feature_names,
        }

    @staticmethod
    def _build_panel_sequences(df, feature_names, scaler_X, scaler_y, sequence_length):
        X_seq, y_seq, y_actual = [], [], []

        for _, company_df in df.sort_values([ENTITY_COLUMN, DATE_COLUMN]).groupby(ENTITY_COLUMN):
            if len(company_df) <= sequence_length:
                continue

            X_scaled = scaler_X.transform(company_df[feature_names].values)
            y_scaled = scaler_y.transform(company_df[[TARGET]].values).ravel()
            y_values = company_df[TARGET].values

            for i in range(sequence_length, len(company_df)):
                X_seq.append(X_scaled[i - sequence_length:i])
                y_seq.append(y_scaled[i])
                y_actual.append(y_values[i])

        return np.asarray(X_seq), np.asarray(y_seq), np.asarray(y_actual)

    def train_lstm(self, train_df, test_df, feature_names, model_name,
                   sequence_length=LSTM_SEQUENCE_LENGTH):
        print(f"\n  Training LSTM: {model_name}")

        try:
            os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
            import tensorflow as tf
            from tensorflow.keras.callbacks import EarlyStopping
            from tensorflow.keras.layers import LSTM, Dense, Dropout
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.optimizers import Adam

            tf.get_logger().setLevel("ERROR")
        except ImportError:
            print("    TensorFlow not available, skipping LSTM")
            return None

        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        scaler_X.fit(train_df[feature_names].values)
        scaler_y.fit(train_df[[TARGET]].values)
        self.scalers[f"LSTM_{model_name}"] = {"X": scaler_X, "y": scaler_y}

        X_train_seq, y_train_seq, y_train_actual = self._build_panel_sequences(
            train_df, feature_names, scaler_X, scaler_y, sequence_length
        )
        X_test_seq, y_test_seq, y_test_actual = self._build_panel_sequences(
            test_df, feature_names, scaler_X, scaler_y, sequence_length
        )

        if len(X_train_seq) == 0 or len(X_test_seq) == 0:
            print(f"    Not enough sequential data for LSTM (seq_len={sequence_length})")
            return None

        model = Sequential([
            LSTM(
                LSTM_UNITS,
                return_sequences=True,
                input_shape=(sequence_length, len(feature_names)),
            ),
            Dropout(0.2),
            LSTM(LSTM_UNITS // 2, return_sequences=False),
            Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(1),
        ])
        model.compile(optimizer=Adam(learning_rate=0.001), loss="mse", metrics=["mae"])

        early_stop = EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=0,
        )

        history = model.fit(
            X_train_seq,
            y_train_seq,
            epochs=LSTM_EPOCHS,
            batch_size=LSTM_BATCH_SIZE,
            validation_data=(X_test_seq, y_test_seq),
            callbacks=[early_stop],
            verbose=0,
        )

        y_pred_train_scaled = model.predict(X_train_seq, verbose=0).ravel()
        y_pred_test_scaled = model.predict(X_test_seq, verbose=0).ravel()

        y_pred_train = scaler_y.inverse_transform(y_pred_train_scaled.reshape(-1, 1)).ravel()
        y_pred_test = scaler_y.inverse_transform(y_pred_test_scaled.reshape(-1, 1)).ravel()

        return {
            "model": model,
            "y_pred_train": y_pred_train,
            "y_pred_test": y_pred_test,
            "y_train": y_train_actual,
            "y_test": y_test_actual,
            "algorithm": "LSTM",
            "feature_set": model_name,
            "history": history,
            "feature_names": feature_names,
        }


def train_all_models(df, feature_sets):
    """
    Train all configured models across all feature tiers.
    """
    print("=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)

    modeler = StockPriceModels()
    all_results = {}

    train_df, test_df, split_date = split_panel_by_date(df)
    print(f"  Shared split date across tiers: {split_date.strftime('%Y-%m-%d')}")

    train_df = train_df.sort_values([DATE_COLUMN, ENTITY_COLUMN]).reset_index(drop=True)
    test_df = test_df.sort_values([DATE_COLUMN, ENTITY_COLUMN]).reset_index(drop=True)

    for tier_name, features in feature_sets.items():
        print(f"\n{'─' * 50}")
        print(f"Feature Tier: {tier_name}")
        print(f"Features ({len(features)}): {features}")
        print(f"{'─' * 50}")

        available = [f for f in features if f in df.columns]
        if not available:
            print(f"  No available features for {tier_name}, skipping")
            continue

        feature_scaler = StandardScaler()
        X_train = feature_scaler.fit_transform(train_df[available].values)
        X_test = feature_scaler.transform(test_df[available].values)
        y_train = train_df[TARGET].values
        y_test = test_df[TARGET].values

        modeler.scalers[f"BASE_{tier_name}"] = feature_scaler

        print(f"  Train matrix: {X_train.shape}")
        print(f"  Test matrix:  {X_test.shape}")

        lr_result = modeler.train_linear_regression(X_train, y_train, X_test, y_test, tier_name)
        lr_result["dates_test"] = test_df[DATE_COLUMN].values
        lr_result["companies_test"] = test_df[ENTITY_COLUMN].values
        all_results[f"LR_{tier_name}"] = lr_result

        xgb_result = modeler.train_xgboost(
            X_train,
            y_train,
            X_test,
            y_test,
            tier_name,
            feature_names=available,
        )
        xgb_result["dates_test"] = test_df[DATE_COLUMN].values
        xgb_result["companies_test"] = test_df[ENTITY_COLUMN].values
        all_results[f"XGB_{tier_name}"] = xgb_result

        lstm_result = modeler.train_lstm(train_df, test_df, available, tier_name)
        if lstm_result is not None:
            all_results[f"LSTM_{tier_name}"] = lstm_result

    print(f"\n✓ Training complete. {len(all_results)} models trained.")
    return all_results, modeler
