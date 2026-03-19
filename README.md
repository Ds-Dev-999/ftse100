# London Market Stock Prediction

Machine learning pipeline for London market equities using only the workbook in the project root
or `data/`:
`Financials and ESG and News Raw data - London Market (2).xlsx`

The system does not use Yahoo Finance, Google data, or synthetic generation. Raw prices, financials, ESG, and news sentiment all come from the workbook.

## Project Structure

```text
ftse100_stock_prediction/
├── config.py
├── main.py
├── dashboard.py
├── analysis_workbench.py
├── requirements.txt
├── Financials and ESG and News Raw data - London Market (2).xlsx
├── data/
├── outputs/
└── src/
    ├── data_collection.py
    ├── data_preprocessing.py
    ├── eda.py
    ├── models.py
    ├── evaluation.py
    ├── feature_importance.py
    └── sentiment_analysis.py
```

## Dataset Rules

- Single source of truth: the Excel workbook in the project root
- The workbook can live in the project root or in `data/`
- No Yahoo Finance downloads
- No Google data sources
- No synthetic stock, ESG, or sentiment generation

## Workbook Coverage

- 17 London market tickers
- Daily observations for 2025
- Market fields: close, open, high, low, volume, turnover, flow, returns
- Financial fields: ROA, ROE, debt/equity, PEG, price-to-book, revenue, net income, EPS
- ESG fields: `TRESGScore`, `TRESGCScore (Combined)`
- News fields: positive, negative, neutral, sentiment score, news count

## Feature Tiers

1. `Market + Financial`
2. `Market + Financial + ESG`
3. `Market + Financial + ESG + News`

The preprocessing step also derives margin, growth, lags, and rolling features directly from workbook columns.

## Quick Start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the full pipeline:

```bash
python main.py
```

Run selected steps:

```bash
python main.py --steps collect preprocess eda train evaluate importance
```

Launch the dashboard:

```bash
streamlit run dashboard.py
```

Launch the analysis workbench:

```bash
streamlit run analysis_workbench.py
```

## Outputs

- `data/raw_panel_data.csv`: cleaned workbook export
- `data/processed_panel_data.csv`: engineered feature set
- `outputs/model_comparison.csv`: evaluation summary
- charts for EDA, prediction quality, and feature importance
- `dashboard.py`: presentation dashboard UI
- `analysis_workbench.py`: deeper interactive analysis UI

## Notes

- The collect step reads the workbook and standardizes column names.
- The train/test split is date-based across the full panel.
- The dashboard, workbench, and pipeline use the same workbook-derived schema.
