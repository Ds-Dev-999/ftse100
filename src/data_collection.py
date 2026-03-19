"""
Workbook ingestion module.
Loads the London market Excel workbook and standardizes it into the raw panel dataset.
"""

import os
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (  # noqa: E402
    ALL_FEATURES,
    DATE_COLUMN,
    DATASET_NAME,
    ENTITY_COLUMN,
    RAW_DATA_FILE,
    SOURCE_COLUMN_MAPPING,
    TARGET,
    TICKER_COLUMN,
    WORKBOOK_FILE,
    WORKSHEET_NAME,
)


def _validate_workbook_columns(df):
    missing = [col for col in SOURCE_COLUMN_MAPPING if col not in df.columns]
    if missing:
        missing_str = ", ".join(missing)
        raise ValueError(f"Workbook is missing required columns: {missing_str}")


def load_workbook_data(workbook_path=WORKBOOK_FILE, sheet_name=WORKSHEET_NAME):
    """
    Load the workbook and standardize its schema.
    """
    if not os.path.exists(workbook_path):
        raise FileNotFoundError(
            f"Workbook not found at {workbook_path}. "
            "Place the Excel file in the project root before running the pipeline."
        )

    print("=" * 60)
    print("LONDON MARKET WORKBOOK INGESTION")
    print("=" * 60)
    print(f"\nSource workbook: {os.path.basename(workbook_path)}")
    print(f"Worksheet: {sheet_name}")

    raw_df = pd.read_excel(workbook_path, sheet_name=sheet_name)
    raw_df = raw_df.loc[:, ~raw_df.columns.astype(str).str.startswith("Unnamed:")]
    raw_df.columns = [str(col).strip() for col in raw_df.columns]

    _validate_workbook_columns(raw_df)

    df = raw_df.rename(columns=SOURCE_COLUMN_MAPPING).copy()
    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    df = df.dropna(subset=[TICKER_COLUMN, DATE_COLUMN, TARGET]).copy()

    # The workbook is ticker-based, so use the ticker as the stable entity label.
    df[ENTITY_COLUMN] = df[TICKER_COLUMN].astype(str).str.strip()

    ordered_cols = [ENTITY_COLUMN, TICKER_COLUMN, DATE_COLUMN] + [
        col for col in ALL_FEATURES if col in df.columns and col != TARGET
    ]
    ordered_cols.insert(3, TARGET)

    df = df[ordered_cols].sort_values([ENTITY_COLUMN, DATE_COLUMN]).reset_index(drop=True)

    # Coerce all non-entity fields to numeric where possible.
    for col in df.columns:
        if col not in {ENTITY_COLUMN, TICKER_COLUMN, DATE_COLUMN}:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def generate_panel_dataset():
    """
    Load the standardized panel dataset from the workbook and save it to CSV.
    """
    df = load_workbook_data()
    df.to_csv(RAW_DATA_FILE, index=False)

    print(f"\nDataset: {DATASET_NAME}")
    print(f"Rows: {len(df):,}")
    print(f"Tickers: {df[TICKER_COLUMN].nunique()}")
    print(
        f"Date range: {df[DATE_COLUMN].min().strftime('%Y-%m-%d')} to "
        f"{df[DATE_COLUMN].max().strftime('%Y-%m-%d')}"
    )
    print(f"Features available: {len(df.columns)}")
    print(f"\n✓ Raw dataset saved to {RAW_DATA_FILE}")

    return df


if __name__ == "__main__":
    generate_panel_dataset()
