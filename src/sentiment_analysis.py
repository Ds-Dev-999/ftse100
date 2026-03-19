"""
Utilities for working with workbook-provided news sentiment fields.
"""

import os
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATE_COLUMN, SENTIMENT_FEATURES  # noqa: E402


class SentimentDatasetAnalyzer:
    """
    Validate and summarize sentiment columns already present in the dataset.
    """

    def __init__(self, sentiment_columns=None):
        self.sentiment_columns = sentiment_columns or SENTIMENT_FEATURES

    def validate_columns(self, df):
        missing = [col for col in self.sentiment_columns if col not in df.columns]
        if missing:
            missing_str = ", ".join(missing)
            raise ValueError(f"Dataset is missing sentiment columns: {missing_str}")
        return True

    def summarize_by_ticker(self, df, ticker_col="Ticker"):
        self.validate_columns(df)
        summary = (
            df.groupby(ticker_col)[self.sentiment_columns]
            .agg(["mean", "min", "max"])
            .round(4)
        )
        return summary

    def aggregate_daily_sentiment(self, df, group_cols=None):
        self.validate_columns(df)
        group_cols = group_cols or ["Ticker", DATE_COLUMN]
        aggregations = {
            "Sentiment_Positive_Mean": "mean",
            "Sentiment_Negative_Mean": "mean",
            "Sentiment_Neutral_Mean": "mean",
            "Sentiment_Score": "mean",
            "News_Count": "sum",
        }
        return df.groupby(group_cols, dropna=False).agg(aggregations).reset_index()


if __name__ == "__main__":
    print("This module validates workbook sentiment columns. Run the main pipeline for full usage.")
