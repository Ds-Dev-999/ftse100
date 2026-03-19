"""
Data preprocessing module.
Builds dataset-derived features, handles missing values, and prepares train/test splits.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (  # noqa: E402
    CORE_FEATURES,
    DATE_COLUMN,
    ENTITY_COLUMN,
    ESG_FEATURES,
    FEATURE_SETS,
    FINANCIAL_FEATURES,
    LSTM_SEQUENCE_LENGTH,
    PROCESSED_DATA_FILE,
    RAW_DATA_FILE,
    SENTIMENT_FEATURES,
    TARGET,
    TEST_SIZE,
    TICKER_COLUMN,
)


def handle_missing_values(df):
    """
    Handle missing values without backward-filling future observations into the past.
    """
    print("\n--- Handling Missing Values ---")
    initial_nulls = int(df.isnull().sum().sum())
    print(f"  Initial null values: {initial_nulls}")

    df = df.sort_values([ENTITY_COLUMN, DATE_COLUMN]).reset_index(drop=True)
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    # The workbook is nearly complete. Forward-fill repeated fundamentals within each
    # ticker and zero-fill any remaining initial change/growth gaps to avoid look-ahead.
    for col in numeric_cols:
        df[col] = df.groupby(ENTITY_COLUMN)[col].transform(lambda x: x.ffill())

    remaining_nulls = int(df[numeric_cols].isnull().sum().sum())
    if remaining_nulls > 0:
        df[numeric_cols] = df[numeric_cols].fillna(0.0)

    final_nulls = int(df.isnull().sum().sum())
    print(f"  Final null values: {final_nulls}")

    return df


def create_dataset_derived_features(df):
    """
    Derive additional financial features strictly from workbook-provided columns.
    """
    print("\n--- Creating Dataset-Derived Features ---")
    df = df.copy()
    df = df.sort_values([ENTITY_COLUMN, DATE_COLUMN]).reset_index(drop=True)

    revenue = df["Revenue_USD_Mn"].replace(0, np.nan)
    df["Net_Profit_Margin"] = (df["Net_Income_USD_Mn"] / revenue) * 100

    for source_col, target_col in [
        ("Revenue_USD_Mn", "Revenue_Growth"),
        ("Net_Income_USD_Mn", "Net_Income_Growth"),
        ("EPS_Actual", "EPS_Growth"),
    ]:
        df[target_col] = (
            df.groupby(ENTITY_COLUMN)[source_col]
            .pct_change()
            .replace([np.inf, -np.inf], np.nan)
            * 100
        )

    df["Intraday_Range_Pct"] = np.where(
        df["Open_Price"].replace(0, np.nan).notna(),
        ((df["High_Price"] - df["Low_Price"]) / df["Open_Price"].replace(0, np.nan)) * 100,
        np.nan,
    )

    created = [
        "Net_Profit_Margin",
        "Revenue_Growth",
        "Net_Income_Growth",
        "EPS_Growth",
        "Intraday_Range_Pct",
    ]
    print(f"  Created {len(created)} derived features")
    return df


def normalize_features(df, features_to_normalize=None, method="standard"):
    """
    Normalize numeric feature columns.
    """
    print(f"\n--- Normalizing Features ({method}) ---")

    if features_to_normalize is None:
        features_to_normalize = CORE_FEATURES + ESG_FEATURES + SENTIMENT_FEATURES

    available_features = [f for f in features_to_normalize if f in df.columns]

    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown method: {method}")

    df_normalized = df.copy()
    df_normalized[available_features] = scaler.fit_transform(df[available_features])

    print(f"  Normalized {len(available_features)} features")
    return df_normalized, scaler


def create_lagged_features(df, lag_days=None):
    """
    Create lagged price and return features.
    """
    print("\n--- Creating Lagged Features ---")
    df = df.copy()
    lag_days = lag_days or [1, 5, 10, 20]
    new_features = []

    for lag in lag_days:
        price_col = f"Stock_Price_Lag_{lag}"
        return_col = f"Return_Lag_{lag}"

        df[price_col] = df.groupby(ENTITY_COLUMN)[TARGET].shift(lag)
        df[return_col] = df.groupby(ENTITY_COLUMN)[TARGET].pct_change(lag) * 100

        new_features.extend([price_col, return_col])

    print(f"  Created {len(new_features)} lagged features")
    return df


def create_rolling_features(df, windows=None):
    """
    Create rolling price, volatility, sentiment, and news features.
    """
    print("\n--- Creating Rolling Features ---")
    df = df.copy()
    windows = windows or [5, 10, 20]
    new_features = []

    for window in windows:
        ma_col = f"MA_{window}"
        vol_col = f"Volatility_{window}"
        sentiment_col = f"Sentiment_MA_{window}"
        news_col = f"News_Count_MA_{window}"

        df[ma_col] = df.groupby(ENTITY_COLUMN)[TARGET].transform(
            lambda x: x.rolling(window=window, min_periods=1).mean()
        )
        df[vol_col] = df.groupby(ENTITY_COLUMN)[TARGET].transform(
            lambda x: x.rolling(window=window, min_periods=1).std()
        )

        if "Sentiment_Score" in df.columns:
            df[sentiment_col] = df.groupby(ENTITY_COLUMN)["Sentiment_Score"].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            new_features.append(sentiment_col)

        if "News_Count" in df.columns:
            df[news_col] = df.groupby(ENTITY_COLUMN)["News_Count"].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            new_features.append(news_col)

        new_features.extend([ma_col, vol_col])

    print(f"  Created {len(new_features)} rolling features")
    return df


def split_panel_by_date(df, test_size=TEST_SIZE):
    """
    Split a panel dataset using a global date cutoff shared by all tickers.
    """
    df = df.sort_values([DATE_COLUMN, ENTITY_COLUMN]).reset_index(drop=True)
    unique_dates = np.sort(df[DATE_COLUMN].dropna().unique())

    if len(unique_dates) < 2:
        raise ValueError("At least two distinct dates are required for train/test splitting.")

    split_idx = max(1, int(len(unique_dates) * (1 - test_size)))
    split_idx = min(split_idx, len(unique_dates) - 1)
    split_date = pd.Timestamp(unique_dates[split_idx])

    train_df = df[df[DATE_COLUMN] < split_date].copy()
    test_df = df[df[DATE_COLUMN] >= split_date].copy()

    print("\n--- Date-Based Panel Split ---")
    print(f"  Split date: {split_date.strftime('%Y-%m-%d')}")
    print(f"  Train rows: {len(train_df):,}")
    print(f"  Test rows:  {len(test_df):,}")

    return train_df, test_df, split_date


def prepare_lstm_sequences(X, y, sequence_length=LSTM_SEQUENCE_LENGTH):
    """
    Convert tabular arrays to rolling sequences for LSTM input.
    """
    X_seq, y_seq = [], []
    for i in range(sequence_length, len(X)):
        X_seq.append(X[i - sequence_length:i])
        y_seq.append(y[i])
    return np.array(X_seq), np.array(y_seq)


def preprocess_pipeline(df=None):
    """
    Full preprocessing pipeline.
    """
    print("=" * 60)
    print("DATA PREPROCESSING PIPELINE")
    print("=" * 60)

    if df is None:
        if os.path.exists(RAW_DATA_FILE):
            df = pd.read_csv(RAW_DATA_FILE, parse_dates=[DATE_COLUMN])
            print(f"Loaded raw data: {df.shape}")
        else:
            raise FileNotFoundError(f"Raw data not found at {RAW_DATA_FILE}")

    df = create_dataset_derived_features(df)
    df = handle_missing_values(df)
    df = create_lagged_features(df)
    df = create_rolling_features(df)
    df = handle_missing_values(df)

    df.to_csv(PROCESSED_DATA_FILE, index=False)
    print(f"\n✓ Processed data saved to {PROCESSED_DATA_FILE}")
    print(f"  Final shape: {df.shape}")

    return df


def get_feature_sets(df, normalize=True):
    """
    Build feature tiers for model training.
    """
    feature_sets = {}

    lag_features = [c for c in df.columns if c.startswith(("Stock_Price_Lag_", "Return_Lag_"))]
    rolling_features = [c for c in df.columns if c.startswith(("MA_", "Volatility_"))]
    sentiment_rolling = [
        c for c in df.columns if c.startswith(("Sentiment_MA_", "News_Count_MA_"))
    ]

    for tier_name, base_features in FEATURE_SETS.items():
        features = list(base_features)
        features.extend(lag_features)
        features.extend(rolling_features)

        if "News" in tier_name:
            features.extend(sentiment_rolling)

        deduped = []
        for feature in features:
            if feature in df.columns and feature not in deduped:
                deduped.append(feature)

        feature_sets[tier_name] = deduped

    if normalize:
        all_feats = []
        for features in feature_sets.values():
            for feature in features:
                if feature not in all_feats:
                    all_feats.append(feature)

        scaler = StandardScaler()
        df_scaled = df.copy()
        df_scaled[all_feats] = scaler.fit_transform(df[all_feats])
        return feature_sets, df_scaled, scaler

    return feature_sets, df, None
