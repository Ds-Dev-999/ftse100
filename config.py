"""
Configuration for the London market stock prediction project.
The Excel workbook in the project root is the single source of truth.
"""

import os

# ============================================================
# Project Paths
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
SRC_DIR = os.path.join(PROJECT_ROOT, "src")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# Dataset Configuration
# ============================================================
DATASET_NAME = "London Market Financials, ESG, and News Dataset"
WORKBOOK_FILENAME = "Financials and ESG and News Raw data - London Market (2).xlsx"
WORKBOOK_CANDIDATES = [
    os.path.join(PROJECT_ROOT, WORKBOOK_FILENAME),
    os.path.join(DATA_DIR, WORKBOOK_FILENAME),
]
WORKBOOK_FILE = next((path for path in WORKBOOK_CANDIDATES if os.path.exists(path)), WORKBOOK_CANDIDATES[0])
WORKSHEET_NAME = "Financials & ESG & News Data"

ENTITY_COLUMN = "Company"
TICKER_COLUMN = "Ticker"
DATE_COLUMN = "Date"
TARGET = "Stock_Price"

SOURCE_COLUMN_MAPPING = {
    "Ticker": "Ticker",
    "Exchange Date": "Date",
    "Close": "Stock_Price",
    "Net": "Price_Net_Change",
    "%Chg": "Price_Pct_Change",
    "Open": "Open_Price",
    "Low": "Low_Price",
    "High": "High_Price",
    "Volume": "Volume",
    "Turnover - USD": "Turnover_USD",
    "Flow": "Flow_USD",
    "TRESGScore": "ESG_Score",
    "TRESGCScore (Combined)": "ESG_Combined",
    "Market Cap - USD (in millions)": "Market_Cap_USD_Mn",
    "PEG Ratio": "PEG_Ratio",
    "Price to BV per share": "Price_to_Book",
    "Revenue - USD (in millions)": "Revenue_USD_Mn",
    "Net Income - USD (in millions)": "Net_Income_USD_Mn",
    "ROE": "ROE",
    "ROA": "ROA",
    "Debt/Equity %": "Debt_to_Equity",
    "EPS Actual": "EPS_Actual",
    "Daily Total Return": "Daily_Total_Return",
    "Sentiment Positive Mean": "Sentiment_Positive_Mean",
    "Sentiment Negative Mean": "Sentiment_Negative_Mean",
    "Sentiment Neutral Mean": "Sentiment_Neutral_Mean",
    "Sentiment Score": "Sentiment_Score",
    "News Count": "News_Count",
}

MARKET_FEATURES = [
    "Open_Price",
    "Low_Price",
    "High_Price",
    "Volume",
    "Turnover_USD",
    "Flow_USD",
    "Market_Cap_USD_Mn",
    "Price_Net_Change",
    "Price_Pct_Change",
    "Daily_Total_Return",
]

FINANCIAL_FEATURES = [
    "ROA",
    "ROE",
    "Debt_to_Equity",
    "PEG_Ratio",
    "Price_to_Book",
    "Revenue_USD_Mn",
    "Net_Income_USD_Mn",
    "EPS_Actual",
    "Net_Profit_Margin",
    "Revenue_Growth",
    "Net_Income_Growth",
    "EPS_Growth",
]

ESG_FEATURES = [
    "ESG_Score",
    "ESG_Combined",
]

SENTIMENT_FEATURES = [
    "Sentiment_Positive_Mean",
    "Sentiment_Negative_Mean",
    "Sentiment_Neutral_Mean",
    "Sentiment_Score",
    "News_Count",
]

CORE_FEATURES = MARKET_FEATURES + FINANCIAL_FEATURES
ALL_FEATURES = CORE_FEATURES + ESG_FEATURES + SENTIMENT_FEATURES

FEATURE_SETS = {
    "Market + Financial": CORE_FEATURES,
    "Market + Financial + ESG": CORE_FEATURES + ESG_FEATURES,
    "Market + Financial + ESG + News": ALL_FEATURES,
}

EDA_FEATURES = [
    TARGET,
    "ROA",
    "ROE",
    "Debt_to_Equity",
    "PEG_Ratio",
    "Price_to_Book",
    "Revenue_USD_Mn",
    "Net_Income_USD_Mn",
    "EPS_Actual",
    "Market_Cap_USD_Mn",
    "Price_Pct_Change",
    "Daily_Total_Return",
    "ESG_Score",
    "ESG_Combined",
    "Sentiment_Score",
    "News_Count",
]

# ============================================================
# Model Configuration
# ============================================================
TEST_SIZE = 0.2
RANDOM_STATE = 42

LSTM_SEQUENCE_LENGTH = 20
LSTM_EPOCHS = 30
LSTM_BATCH_SIZE = 32
LSTM_UNITS = 64

XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_STATE,
}

# ============================================================
# Visualization Configuration
# ============================================================
PLOT_STYLE = "seaborn-v0_8-darkgrid"
FIGURE_DPI = 150
COLOR_PALETTE = [
    "#2E86AB",
    "#A23B72",
    "#F18F01",
    "#C73E1D",
    "#3B1F2B",
    "#44BBA4",
]

# ============================================================
# Data Files
# ============================================================
RAW_DATA_FILE = os.path.join(DATA_DIR, "raw_panel_data.csv")
PROCESSED_DATA_FILE = os.path.join(DATA_DIR, "processed_panel_data.csv")
RESULTS_FILE = os.path.join(DATA_DIR, "model_results.csv")
