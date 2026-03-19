"""
Exploratory data analysis for the London market workbook dataset.
"""

import math
import os
import sys
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (  # noqa: E402
    COLOR_PALETTE,
    DATE_COLUMN,
    EDA_FEATURES,
    ESG_FEATURES,
    FIGURE_DPI,
    OUTPUT_DIR,
    PLOT_STYLE,
    PROCESSED_DATA_FILE,
    TARGET,
)

plt.style.use(PLOT_STYLE)
sns.set_palette(COLOR_PALETTE)


def _dynamic_axes(count, max_cols=3, width=6, height=4.5):
    cols = min(max_cols, max(1, count))
    rows = math.ceil(count / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(width * cols, height * rows))
    axes = np.atleast_1d(axes).ravel()
    return fig, axes


def plot_stock_price_distribution(df, save=True):
    companies = df["Company"].unique()
    fig, axes = _dynamic_axes(len(companies), max_cols=3)
    fig.suptitle("Close Price Distribution by Ticker", fontsize=16, fontweight="bold")

    for idx, company in enumerate(companies):
        ax = axes[idx]
        company_data = df[df["Company"] == company][TARGET]
        ax.hist(
            company_data,
            bins=40,
            color=COLOR_PALETTE[idx % len(COLOR_PALETTE)],
            alpha=0.75,
            edgecolor="white",
        )
        ax.set_title(company, fontsize=11, fontweight="bold")
        ax.set_xlabel("Close Price")
        ax.set_ylabel("Frequency")
        ax.axvline(company_data.mean(), color="red", linestyle="--", linewidth=1.2)

    for idx in range(len(companies), len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    if save:
        path = os.path.join(OUTPUT_DIR, "stock_price_distribution.png")
        plt.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  ✓ Saved: {path}")
    plt.close()


def plot_stock_price_timeseries(df, save=True):
    fig, ax = plt.subplots(figsize=(16, 8))
    fig.suptitle("London Market Close Prices Over Time", fontsize=16, fontweight="bold")

    for idx, company in enumerate(df["Company"].unique()):
        company_data = df[df["Company"] == company]
        ax.plot(
            company_data[DATE_COLUMN],
            company_data[TARGET],
            label=company,
            color=COLOR_PALETTE[idx % len(COLOR_PALETTE)],
            linewidth=1.4,
            alpha=0.85,
        )

    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Close Price", fontsize=12)
    ax.legend(fontsize=8, ncol=3)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save:
        path = os.path.join(OUTPUT_DIR, "stock_price_timeseries.png")
        plt.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  ✓ Saved: {path}")
    plt.close()


def plot_esg_score_distribution(df, save=True):
    esg_cols = [col for col in ESG_FEATURES if col in df.columns]
    if not esg_cols:
        print("  ESG plots skipped: no ESG columns available")
        return

    fig, axes = _dynamic_axes(len(esg_cols), max_cols=2, width=7, height=5)
    fig.suptitle("ESG Score Distributions", fontsize=16, fontweight="bold")

    for idx, col in enumerate(esg_cols):
        ax = axes[idx]
        for company in df["Company"].unique():
            company_data = df[df["Company"] == company][col]
            ax.hist(company_data, bins=30, alpha=0.45, label=company, edgecolor="white")

        ax.set_title(col.replace("_", " "), fontsize=12, fontweight="bold")
        ax.set_xlabel("Score")
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=7)

    for idx in range(len(esg_cols), len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    if save:
        path = os.path.join(OUTPUT_DIR, "esg_score_distribution.png")
        plt.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  ✓ Saved: {path}")
    plt.close()


def plot_sentiment_distribution(df, save=True):
    if "Sentiment_Score" not in df.columns:
        print("  Sentiment plots skipped: no sentiment column available")
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("News Sentiment Analysis", fontsize=16, fontweight="bold")

    ax = axes[0]
    for idx, company in enumerate(df["Company"].unique()):
        company_data = df[df["Company"] == company]["Sentiment_Score"]
        ax.hist(company_data, bins=40, alpha=0.45, label=company, edgecolor="white")
    ax.set_title("Sentiment Score Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Sentiment Score")
    ax.set_ylabel("Frequency")
    ax.axvline(0, color="black", linestyle="--", alpha=0.5)
    ax.legend(fontsize=7)

    ax = axes[1]
    for idx, company in enumerate(df["Company"].unique()):
        company_data = df[df["Company"] == company].sort_values(DATE_COLUMN)
        rolling_sent = company_data["Sentiment_Score"].rolling(20, min_periods=1).mean()
        ax.plot(
            company_data[DATE_COLUMN],
            rolling_sent,
            label=company,
            color=COLOR_PALETTE[idx % len(COLOR_PALETTE)],
            linewidth=1.2,
            alpha=0.85,
        )
    ax.set_title("Sentiment Score Over Time (20-day MA)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sentiment Score")
    ax.axhline(0, color="black", linestyle="--", alpha=0.3)
    ax.legend(fontsize=7, ncol=2)

    plt.tight_layout()
    if save:
        path = os.path.join(OUTPUT_DIR, "sentiment_distribution.png")
        plt.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  ✓ Saved: {path}")
    plt.close()


def plot_correlation_heatmap(df, save=True):
    available_cols = [col for col in EDA_FEATURES if col in df.columns]
    if len(available_cols) < 2:
        print("  Correlation heatmap skipped: not enough numeric columns")
        return

    fig, ax = plt.subplots(figsize=(16, 12))
    corr_matrix = df[available_cols].corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "Correlation Coefficient"},
    )
    ax.set_title("Correlation Heatmap", fontsize=16, fontweight="bold")

    plt.tight_layout()
    if save:
        path = os.path.join(OUTPUT_DIR, "correlation_heatmap.png")
        plt.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  ✓ Saved: {path}")
    plt.close()


def plot_sentiment_heatmap(df, save=True):
    if "Sentiment_Score" not in df.columns:
        print("  Sentiment heatmap skipped: no sentiment column available")
        return

    fig, ax = plt.subplots(figsize=(16, 6))
    df_temp = df.copy()
    df_temp["YearMonth"] = df_temp[DATE_COLUMN].dt.to_period("M").astype(str)

    pivot = df_temp.pivot_table(
        values="Sentiment_Score",
        index="Company",
        columns="YearMonth",
        aggfunc="mean",
    )

    sns.heatmap(
        pivot,
        cmap="RdYlGn",
        center=0,
        annot=False,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "Average Sentiment Score"},
    )

    ax.set_title("Monthly Sentiment Heatmap by Ticker", fontsize=16, fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Ticker")
    plt.xticks(rotation=45, ha="right", fontsize=8)

    plt.tight_layout()
    if save:
        path = os.path.join(OUTPUT_DIR, "sentiment_heatmap.png")
        plt.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  ✓ Saved: {path}")
    plt.close()


def plot_esg_vs_stock_price(df, save=True):
    esg_cols = [col for col in ESG_FEATURES if col in df.columns]
    if not esg_cols:
        print("  ESG scatter plots skipped: no ESG columns available")
        return

    fig, axes = _dynamic_axes(len(esg_cols), max_cols=2, width=7, height=5)
    fig.suptitle("ESG Metrics vs Close Price", fontsize=16, fontweight="bold")

    for idx, col in enumerate(esg_cols):
        ax = axes[idx]
        for cidx, company in enumerate(df["Company"].unique()):
            company_data = df[df["Company"] == company]
            ax.scatter(
                company_data[col],
                company_data[TARGET],
                alpha=0.3,
                s=10,
                label=company,
                color=COLOR_PALETTE[cidx % len(COLOR_PALETTE)],
            )

        ax.set_title(f"{col.replace('_', ' ')} vs Close Price", fontsize=12, fontweight="bold")
        ax.set_xlabel(col.replace("_", " "))
        ax.set_ylabel("Close Price")
        ax.legend(fontsize=7)

    for idx in range(len(esg_cols), len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    if save:
        path = os.path.join(OUTPUT_DIR, "esg_vs_stock_price.png")
        plt.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  ✓ Saved: {path}")
    plt.close()


def run_eda(df=None, save=True):
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    if df is None:
        if os.path.exists(PROCESSED_DATA_FILE):
            df = pd.read_csv(PROCESSED_DATA_FILE, parse_dates=[DATE_COLUMN])
        else:
            raise FileNotFoundError("Processed data file not found. Run preprocessing first.")

    print(f"\nDataset shape: {df.shape}")
    print(f"Tickers: {df['Company'].nunique()}")
    print(f"Date range: {df[DATE_COLUMN].min()} to {df[DATE_COLUMN].max()}")

    print("\n--- Summary Statistics ---")
    print(df.describe().round(2).to_string())

    print("\n--- Generating Visualizations ---")
    plot_stock_price_distribution(df, save)
    plot_stock_price_timeseries(df, save)
    plot_esg_score_distribution(df, save)
    plot_sentiment_distribution(df, save)
    plot_correlation_heatmap(df, save)
    plot_sentiment_heatmap(df, save)
    plot_esg_vs_stock_price(df, save)

    print("\n✓ EDA complete. Visualizations saved to outputs/")
    return df


if __name__ == "__main__":
    run_eda()
