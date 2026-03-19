"""
Expanded Streamlit dashboard for the workbook-only London market pipeline.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from config import (  # noqa: E402
    CORE_FEATURES,
    DATASET_NAME,
    DATE_COLUMN,
    ESG_FEATURES,
    SENTIMENT_FEATURES,
    TARGET,
    WORKBOOK_FILE,
)
from src.app_data import load_data, load_model_metrics, run_quick_models  # noqa: E402


st.set_page_config(
    page_title="London Market Intelligence Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    :root {
        --ink: #e8eef2;
        --muted: #9fb3c8;
        --line: rgba(255, 255, 255, 0.08);
        --surface: rgba(255, 255, 255, 0.06);
        --surface-strong: rgba(255, 255, 255, 0.10);
        --teal: #44bba4;
        --blue: #2e86ab;
        --amber: #f18f01;
        --berry: #a23b72;
        --red: #c73e1d;
    }

    .main, .stApp {
        font-family: "Avenir Next", "Segoe UI", sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(68, 187, 164, 0.12), transparent 28%),
            radial-gradient(circle at top right, rgba(241, 143, 1, 0.10), transparent 26%),
            linear-gradient(145deg, #09111f 0%, #121f33 46%, #0f3443 100%);
    }

    .main .block-container {
        padding-top: 1rem;
        padding-bottom: 1.3rem;
    }

    h1, h2, h3 {
        color: var(--ink) !important;
    }

    .hero-shell {
        display: grid;
        grid-template-columns: 1.7fr 1fr;
        gap: 18px;
        margin-bottom: 18px;
    }

    .hero-card {
        background: linear-gradient(135deg, rgba(10, 18, 34, 0.88), rgba(19, 42, 59, 0.72));
        border: 1px solid var(--line);
        border-radius: 20px;
        padding: 24px 26px;
        box-shadow: 0 18px 42px rgba(0, 0, 0, 0.22);
        backdrop-filter: blur(10px);
    }

    .hero-title {
        font-size: 34px;
        font-weight: 700;
        line-height: 1.05;
        margin: 0 0 12px 0;
        letter-spacing: -0.03em;
        color: var(--ink);
    }

    .hero-copy {
        color: var(--muted);
        line-height: 1.7;
        font-size: 15px;
        margin: 0;
    }

    .tag-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 16px;
    }

    .tag {
        display: inline-block;
        padding: 7px 11px;
        border-radius: 999px;
        background: rgba(68, 187, 164, 0.10);
        border: 1px solid rgba(68, 187, 164, 0.18);
        color: #7fe0d0;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    .metric-card {
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.08), rgba(255, 255, 255, 0.03));
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 18px;
        min-height: 122px;
        box-shadow: 0 14px 32px rgba(0, 0, 0, 0.16);
        backdrop-filter: blur(10px);
    }

    .metric-label {
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.10em;
        font-size: 11px;
        margin: 0 0 10px 0;
    }

    .metric-value {
        color: var(--ink);
        font-size: 30px;
        font-weight: 700;
        margin: 0 0 6px 0;
    }

    .metric-note {
        color: var(--muted);
        font-size: 13px;
        line-height: 1.4;
        margin: 0;
    }

    .section-header {
        background: linear-gradient(90deg, rgba(68, 187, 164, 0.20), rgba(68, 187, 164, 0.02));
        padding: 10px 14px;
        border-left: 4px solid var(--teal);
        border-radius: 0 10px 10px 0;
        margin: 16px 0 14px 0;
        color: var(--ink);
        font-size: 17px;
        font-weight: 700;
    }

    .info-box {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 15px;
        color: var(--muted);
        line-height: 1.65;
        font-size: 13px;
    }

    .highlight {
        color: var(--ink);
        font-weight: 700;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(10, 18, 34, 0.96), rgba(14, 32, 45, 0.98));
    }
</style>
""",
    unsafe_allow_html=True,
)


def metric_card(label, value, note, color=None):
    style = f' style="color: {color};"' if color else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <p class="metric-label">{label}</p>
            <p class="metric-value"{style}>{value}</p>
            <p class="metric-note">{note}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def apply_dark_layout(fig, height=420):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#D9E2EC"),
        legend=dict(bgcolor="rgba(0,0,0,0.18)"),
        margin=dict(l=30, r=20, t=70, b=35),
    )
    return fig


def ensure_date_range(df, date_range):
    if len(date_range) == 2:
        mask = (
            (df[DATE_COLUMN] >= pd.Timestamp(date_range[0]))
            & (df[DATE_COLUMN] <= pd.Timestamp(date_range[1]))
        )
        return df[mask].copy()
    return df.copy()


def safe_pct_change(last_value, first_value):
    if first_value in (0, None) or pd.isna(first_value):
        return np.nan
    return ((last_value - first_value) / first_value) * 100


def build_summary_table(df):
    summary = (
        df.groupby("Company", as_index=False)
        .agg(
            Latest_Close=(TARGET, "last"),
            Start_Close=(TARGET, "first"),
            Mean_Close=(TARGET, "mean"),
            Price_Volatility=(TARGET, "std"),
            ESG_Combined=("ESG_Combined", "mean"),
            Sentiment_Score=("Sentiment_Score", "mean"),
            News_Count=("News_Count", "sum"),
            Market_Cap_USD_Mn=("Market_Cap_USD_Mn", "mean"),
            ROE=("ROE", "mean"),
            ROA=("ROA", "mean"),
            Net_Profit_Margin=("Net_Profit_Margin", "mean"),
            Revenue_Growth=("Revenue_Growth", "mean"),
            EPS_Growth=("EPS_Growth", "mean"),
            Price_to_Book=("Price_to_Book", "mean"),
            PEG_Ratio=("PEG_Ratio", "mean"),
        )
        .sort_values("Company")
    )
    summary["Period_Return_Pct"] = (
        (summary["Latest_Close"] - summary["Start_Close"])
        / summary["Start_Close"].replace(0, np.nan)
        * 100
    )
    summary["Volatility_Pct"] = (
        summary["Price_Volatility"] / summary["Mean_Close"].replace(0, np.nan) * 100
    )
    return summary


def build_category_importance(importance_df):
    core_imp = importance_df[importance_df["Feature"].isin(CORE_FEATURES)]["Importance_Pct"].sum()
    esg_imp = importance_df[importance_df["Feature"].isin(ESG_FEATURES)]["Importance_Pct"].sum()
    news_imp = importance_df[importance_df["Feature"].isin(SENTIMENT_FEATURES)]["Importance_Pct"].sum()
    engineered_imp = max(0.0, 100 - core_imp - esg_imp - news_imp)

    return pd.DataFrame(
        {
            "Category": ["Market + Financial", "ESG", "News", "Engineered"],
            "Importance": [core_imp, esg_imp, news_imp, engineered_imp],
        }
    )


def main():
    with st.sidebar:
        st.markdown(
            """
            <div style="text-align: center; padding: 18px 0 12px 0;">
                <h1 style="font-size: 24px; margin: 0;">London Market</h1>
                <p style="color: #9fb3c8; font-size: 13px; margin-top: 4px;">
                    Expanded intelligence dashboard
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("---")

    df, data_type = load_data()
    if df is None:
        st.error("No dataset found. Run `python main.py` first.")
        return

    df = df.sort_values(["Company", DATE_COLUMN]).reset_index(drop=True)
    companies = sorted(df["Company"].unique())

    with st.sidebar:
        st.markdown('<div class="section-header">Controls</div>', unsafe_allow_html=True)

        default_compare = companies[: min(6, len(companies))]
        selected_companies = st.multiselect(
            "Compare Tickers",
            companies,
            default=default_compare,
        )
        focus_company = st.selectbox("Focus Ticker", companies, index=0)
        benchmark_company = st.selectbox(
            "Benchmark Ticker",
            companies,
            index=1 if len(companies) > 1 else 0,
        )
        rolling_window = st.slider("Rolling Window", 5, 60, 20, 5)
        top_feature_count = st.slider("Top Features Shown", 5, 20, 12, 1)

        numeric_features = [
            col
            for col in df.select_dtypes(include=[np.number]).columns
            if col not in {TARGET}
        ]
        factor_x = st.selectbox("Factor X", numeric_features, index=0)
        factor_y = st.selectbox(
            "Factor Y",
            numeric_features,
            index=min(8, len(numeric_features) - 1),
        )
        ranking_metric = st.selectbox(
            "Peer Ranking Metric",
            [
                "Period_Return_Pct",
                "Volatility_Pct",
                "ESG_Combined",
                "Sentiment_Score",
                "News_Count",
                "ROE",
                "Price_to_Book",
            ],
            index=0,
        )
        use_filtered_models = st.checkbox("Run quick models on filtered view", value=True)

        date_range = st.date_input(
            "Date Range",
            value=(df[DATE_COLUMN].min(), df[DATE_COLUMN].max()),
            min_value=df[DATE_COLUMN].min(),
            max_value=df[DATE_COLUMN].max(),
        )

        st.markdown("---")
        st.markdown(
            f"""
            <div class="info-box">
                <strong>Dataset Info</strong><br>
                Source: <span class="highlight">{os.path.basename(WORKBOOK_FILE)}</span><br>
                Records: <span class="highlight">{len(df):,}</span><br>
                Tickers: <span class="highlight">{df['Company'].nunique()}</span><br>
                Period: <span class="highlight">{df[DATE_COLUMN].min().strftime('%Y-%m-%d')}</span> to
                <span class="highlight">{df[DATE_COLUMN].max().strftime('%Y-%m-%d')}</span><br>
                Data mode: <span class="highlight">{data_type}</span><br>
                Dataset: <span class="highlight">{DATASET_NAME}</span><br>
                Workbench: <span class="highlight">streamlit run analysis_workbench.py</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if focus_company not in selected_companies:
        selected_companies = selected_companies + [focus_company]
    if benchmark_company not in selected_companies:
        selected_companies = selected_companies + [benchmark_company]
    if not selected_companies:
        selected_companies = companies

    df_filtered = ensure_date_range(df, date_range)
    df_filtered = df_filtered[df_filtered["Company"].isin(selected_companies)].copy()
    df_filtered = df_filtered.sort_values(["Company", DATE_COLUMN]).reset_index(drop=True)

    focus_data = df_filtered[df_filtered["Company"] == focus_company].copy()
    benchmark_data = df_filtered[df_filtered["Company"] == benchmark_company].copy()
    summary = build_summary_table(df_filtered)
    summary = summary.sort_values(ranking_metric, ascending=False).reset_index(drop=True)
    metrics_df = load_model_metrics()

    if not focus_data.empty:
        latest = focus_data.iloc[-1]
        first_price = focus_data[TARGET].iloc[0]
        focus_return = safe_pct_change(latest[TARGET], first_price)
        focus_volatility = focus_data[TARGET].std() / focus_data[TARGET].mean() * 100
        focus_esg = focus_data["ESG_Combined"].mean()
        focus_sentiment = focus_data["Sentiment_Score"].mean()
    else:
        latest = None
        focus_return = np.nan
        focus_volatility = np.nan
        focus_esg = np.nan
        focus_sentiment = np.nan

    if not benchmark_data.empty:
        bench_return = safe_pct_change(
            benchmark_data[TARGET].iloc[-1], benchmark_data[TARGET].iloc[0]
        )
    else:
        bench_return = np.nan

    relative_return = focus_return - bench_return if pd.notna(focus_return) and pd.notna(bench_return) else np.nan
    total_news = int(df_filtered["News_Count"].sum()) if "News_Count" in df_filtered else 0
    avg_market_cap = df_filtered["Market_Cap_USD_Mn"].mean()
    model_input = df_filtered if use_filtered_models else df

    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="hero-card">
                <p class="hero-title">London Market Intelligence Dashboard</p>
                <p class="hero-copy">
                    A richer interface for exploring price action, financials, ESG, news sentiment,
                    and model behavior from the workbook-derived panel. Use the sidebar to compare
                    multiple tickers, tune analysis windows, and switch model views.
                </p>
                <div class="tag-row">
                    <span class="tag">Workbook Only</span>
                    <span class="tag">{len(selected_companies)} Tickers In View</span>
                    <span class="tag">Focus: {focus_company}</span>
                    <span class="tag">Benchmark: {benchmark_company}</span>
                    <span class="tag">Rolling Window: {rolling_window}D</span>
                </div>
            </div>
            <div class="hero-card">
                <p class="hero-title" style="font-size: 23px;">Current Lens</p>
                <p class="hero-copy">
                    Date range: <strong>{df_filtered[DATE_COLUMN].min().strftime('%Y-%m-%d')}</strong> to
                    <strong>{df_filtered[DATE_COLUMN].max().strftime('%Y-%m-%d')}</strong><br>
                    Rows in view: <strong>{len(df_filtered):,}</strong><br>
                    Numeric features: <strong>{df_filtered.select_dtypes(include=[np.number]).shape[1]}</strong><br>
                    Model scope: <strong>{"Filtered dashboard view" if use_filtered_models else "Full processed dataset"}</strong>
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_cols = st.columns(6)
    with metric_cols[0]:
        metric_card(
            "Latest Close",
            f"{latest[TARGET]:.2f}" if latest is not None else "N/A",
            focus_company,
            color="#44BBA4",
        )
    with metric_cols[1]:
        metric_card(
            "Period Return",
            f"{focus_return:+.2f}%" if pd.notna(focus_return) else "N/A",
            "Focus ticker total return",
            color="#27AE60" if pd.notna(focus_return) and focus_return >= 0 else "#E74C3C",
        )
    with metric_cols[2]:
        metric_card(
            "Relative Return",
            f"{relative_return:+.2f}%" if pd.notna(relative_return) else "N/A",
            f"Versus {benchmark_company}",
            color="#44BBA4" if pd.notna(relative_return) and relative_return >= 0 else "#F18F01",
        )
    with metric_cols[3]:
        metric_card(
            "Volatility",
            f"{focus_volatility:.2f}%" if pd.notna(focus_volatility) else "N/A",
            f"{focus_company} price volatility",
        )
    with metric_cols[4]:
        metric_card(
            "Average ESG",
            f"{focus_esg:.2f}" if pd.notna(focus_esg) else "N/A",
            "Mean combined ESG score",
        )
    with metric_cols[5]:
        metric_card(
            "News Flow",
            f"{total_news:,}",
            f"Avg market cap {avg_market_cap:,.0f}m USD" if pd.notna(avg_market_cap) else "News count in view",
        )

    tabs = st.tabs(
        [
            "Overview",
            "Price Lab",
            "Fundamentals",
            "ESG & News",
            "Model Lab",
            "Explorer",
        ]
    )

    with tabs[0]:
        st.markdown('<div class="section-header">Market Overview</div>', unsafe_allow_html=True)

        normalized = df_filtered.copy()
        normalized["Normalized_Close"] = normalized.groupby("Company")[TARGET].transform(
            lambda x: (x / x.iloc[0]) * 100 if len(x) else x
        )

        fig_overview = go.Figure()
        for company in selected_companies:
            comp = normalized[normalized["Company"] == company]
            if comp.empty:
                continue
            width = 3.3 if company == focus_company else 2.3 if company == benchmark_company else 1.7
            opacity = 1.0 if company == focus_company else 0.85 if company == benchmark_company else 0.45
            dash = "dash" if company == benchmark_company else "solid"
            fig_overview.add_trace(
                go.Scatter(
                    x=comp[DATE_COLUMN],
                    y=comp["Normalized_Close"],
                    name=company,
                    mode="lines",
                    line=dict(width=width, dash=dash),
                    opacity=opacity,
                )
            )

        fig_overview.update_layout(
            title="Normalized Price Performance",
            xaxis_title="Date",
            yaxis_title="Indexed Close (Start = 100)",
        )
        apply_dark_layout(fig_overview, height=470)
        st.plotly_chart(fig_overview, use_container_width=True)

        col1, col2 = st.columns([1.05, 0.95])
        with col1:
            heat = df_filtered.copy()
            heat["YearMonth"] = heat[DATE_COLUMN].dt.to_period("M").astype(str)
            monthly_heat = heat.pivot_table(
                values="Daily_Total_Return",
                index="Company",
                columns="YearMonth",
                aggfunc="mean",
            )
            fig_heat = px.imshow(
                monthly_heat,
                aspect="auto",
                color_continuous_scale="RdYlGn",
                title="Average Monthly Return Heatmap",
                labels=dict(color="Daily Return"),
            )
            apply_dark_layout(fig_heat, height=390)
            fig_heat.update_xaxes(side="bottom")
            st.plotly_chart(fig_heat, use_container_width=True)

        with col2:
            st.markdown("##### Peer Scorecard")
            display_summary = summary[
                [
                    "Company",
                    "Period_Return_Pct",
                    "Volatility_Pct",
                    "ESG_Combined",
                    "Sentiment_Score",
                    "News_Count",
                    "ROE",
                ]
            ]
            st.dataframe(
                display_summary.style.format(
                    {
                        "Period_Return_Pct": "{:+.2f}%",
                        "Volatility_Pct": "{:.2f}%",
                        "ESG_Combined": "{:.2f}",
                        "Sentiment_Score": "{:+.3f}",
                        "News_Count": "{:,.0f}",
                        "ROE": "{:.2f}",
                    }
                ),
                use_container_width=True,
                height=390,
            )

        fig_bubble = px.scatter(
            summary,
            x="Volatility_Pct",
            y="Period_Return_Pct",
            size="Market_Cap_USD_Mn",
            color="Sentiment_Score",
            hover_name="Company",
            color_continuous_scale="Tealrose",
            title="Return vs Volatility vs Sentiment",
        )
        fig_bubble.update_layout(
            xaxis_title="Volatility %",
            yaxis_title="Period Return %",
        )
        apply_dark_layout(fig_bubble, height=420)
        st.plotly_chart(fig_bubble, use_container_width=True)

    with tabs[1]:
        st.markdown('<div class="section-header">Price And Technical Analysis</div>', unsafe_allow_html=True)

        if focus_data.empty:
            st.info("No data available for the selected focus ticker.")
        else:
            focus_price = focus_data.copy()
            focus_price["MA_Selected"] = focus_price[TARGET].rolling(rolling_window, min_periods=1).mean()
            focus_price["Rolling_Volatility"] = (
                focus_price[TARGET].rolling(rolling_window, min_periods=2).std()
            )
            focus_price["Rolling_Return"] = focus_price[TARGET].pct_change(rolling_window) * 100

            fig_candle = make_subplots(
                rows=3,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.03,
                row_heights=[0.5, 0.22, 0.28],
            )
            fig_candle.add_trace(
                go.Candlestick(
                    x=focus_price[DATE_COLUMN],
                    open=focus_price["Open_Price"],
                    high=focus_price["High_Price"],
                    low=focus_price["Low_Price"],
                    close=focus_price[TARGET],
                    name="OHLC",
                    increasing_line_color="#44BBA4",
                    decreasing_line_color="#C73E1D",
                ),
                row=1,
                col=1,
            )
            fig_candle.add_trace(
                go.Scatter(
                    x=focus_price[DATE_COLUMN],
                    y=focus_price["MA_Selected"],
                    name=f"MA {rolling_window}",
                    line=dict(color="#F18F01", width=2),
                ),
                row=1,
                col=1,
            )
            fig_candle.add_trace(
                go.Bar(
                    x=focus_price[DATE_COLUMN],
                    y=focus_price["Volume"],
                    name="Volume",
                    marker_color="rgba(46,134,171,0.65)",
                ),
                row=2,
                col=1,
            )
            fig_candle.add_trace(
                go.Scatter(
                    x=focus_price[DATE_COLUMN],
                    y=focus_price["Rolling_Volatility"],
                    name=f"Volatility {rolling_window}",
                    line=dict(color="#A23B72", width=2),
                ),
                row=3,
                col=1,
            )
            fig_candle.update_layout(
                title=f"{focus_company}: OHLC, Moving Average, and Rolling Volatility",
                xaxis_rangeslider_visible=False,
            )
            apply_dark_layout(fig_candle, height=760)
            st.plotly_chart(fig_candle, use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                compare_frame = df_filtered[df_filtered["Company"].isin([focus_company, benchmark_company])].copy()
                compare_frame["Normalized_Close"] = compare_frame.groupby("Company")[TARGET].transform(
                    lambda x: (x / x.iloc[0]) * 100 if len(x) else x
                )
                fig_compare = px.line(
                    compare_frame,
                    x=DATE_COLUMN,
                    y="Normalized_Close",
                    color="Company",
                    title=f"{focus_company} vs {benchmark_company}",
                    color_discrete_sequence=["#44BBA4", "#F18F01"],
                )
                apply_dark_layout(fig_compare, height=360)
                st.plotly_chart(fig_compare, use_container_width=True)

            with col2:
                fig_distribution = px.histogram(
                    focus_price,
                    x="Daily_Total_Return",
                    nbins=50,
                    title=f"{focus_company} Daily Return Distribution",
                    color_discrete_sequence=["#2E86AB"],
                )
                apply_dark_layout(fig_distribution, height=360)
                fig_distribution.update_layout(bargap=0.05)
                st.plotly_chart(fig_distribution, use_container_width=True)

    with tabs[2]:
        st.markdown('<div class="section-header">Fundamental And Valuation Views</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            factor_scatter = px.scatter(
                df_filtered,
                x=factor_x,
                y=factor_y,
                color="Company",
                size="Market_Cap_USD_Mn",
                hover_data=[TARGET, "ROE", "ROA", "Price_to_Book"],
                title=f"{factor_x} vs {factor_y}",
            )
            apply_dark_layout(factor_scatter, height=420)
            st.plotly_chart(factor_scatter, use_container_width=True)

        with col2:
            fig_valuation = px.scatter(
                summary,
                x="Price_to_Book",
                y="PEG_Ratio",
                color="Period_Return_Pct",
                size="Market_Cap_USD_Mn",
                hover_name="Company",
                color_continuous_scale="RdYlGn",
                title="Valuation Map: Price to Book vs PEG",
            )
            fig_valuation.update_layout(
                xaxis_title="Price to Book",
                yaxis_title="PEG Ratio",
            )
            apply_dark_layout(fig_valuation, height=420)
            st.plotly_chart(fig_valuation, use_container_width=True)

        if not focus_data.empty:
            focus_metrics = (
                focus_data[
                    [
                        DATE_COLUMN,
                        "ROE",
                        "ROA",
                        "Net_Profit_Margin",
                        "Revenue_Growth",
                        "EPS_Growth",
                    ]
                ]
                .melt(id_vars=DATE_COLUMN, var_name="Metric", value_name="Value")
            )
            fig_fundamentals = px.line(
                focus_metrics,
                x=DATE_COLUMN,
                y="Value",
                color="Metric",
                title=f"{focus_company} Fundamental Trend Stack",
            )
            apply_dark_layout(fig_fundamentals, height=430)
            st.plotly_chart(fig_fundamentals, use_container_width=True)

        st.markdown("##### Peer Ranking Table")
        st.dataframe(
            summary[
                [
                    "Company",
                    "ROE",
                    "ROA",
                    "Net_Profit_Margin",
                    "Price_to_Book",
                    "PEG_Ratio",
                    "Period_Return_Pct",
                ]
            ].style.format(
                {
                    "ROE": "{:.2f}",
                    "ROA": "{:.2f}",
                    "Net_Profit_Margin": "{:.2f}",
                    "Price_to_Book": "{:.2f}",
                    "PEG_Ratio": "{:.2f}",
                    "Period_Return_Pct": "{:+.2f}%",
                }
            ),
            use_container_width=True,
            height=280,
        )

    with tabs[3]:
        st.markdown('<div class="section-header">ESG And News Signal Analysis</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            fig_esg_sent = px.scatter(
                summary,
                x="ESG_Combined",
                y="Sentiment_Score",
                size="News_Count",
                color="Period_Return_Pct",
                hover_name="Company",
                color_continuous_scale="Tealrose",
                title="ESG vs Sentiment Signal Map",
            )
            apply_dark_layout(fig_esg_sent, height=400)
            st.plotly_chart(fig_esg_sent, use_container_width=True)

        with col2:
            if not focus_data.empty:
                signal_frame = focus_data[
                    [
                        DATE_COLUMN,
                        "Sentiment_Positive_Mean",
                        "Sentiment_Negative_Mean",
                        "Sentiment_Neutral_Mean",
                    ]
                ].melt(id_vars=DATE_COLUMN, var_name="Signal", value_name="Score")
                fig_signal = px.area(
                    signal_frame,
                    x=DATE_COLUMN,
                    y="Score",
                    color="Signal",
                    title=f"{focus_company} News Tone Mix",
                    color_discrete_sequence=["#44BBA4", "#C73E1D", "#2E86AB"],
                )
                apply_dark_layout(fig_signal, height=400)
                st.plotly_chart(fig_signal, use_container_width=True)

        if not focus_data.empty:
            fig_combo = make_subplots(specs=[[{"secondary_y": True}]])
            fig_combo.add_trace(
                go.Scatter(
                    x=focus_data[DATE_COLUMN],
                    y=focus_data["Sentiment_Score"].rolling(rolling_window, min_periods=1).mean(),
                    name=f"Sentiment {rolling_window}D",
                    line=dict(color="#44BBA4", width=2.4),
                ),
                secondary_y=False,
            )
            fig_combo.add_trace(
                go.Scatter(
                    x=focus_data[DATE_COLUMN],
                    y=focus_data["ESG_Combined"],
                    name="ESG Combined",
                    line=dict(color="#F18F01", width=2, dash="dot"),
                ),
                secondary_y=False,
            )
            fig_combo.add_trace(
                go.Bar(
                    x=focus_data[DATE_COLUMN],
                    y=focus_data["News_Count"],
                    name="News Count",
                    marker_color="rgba(46,134,171,0.45)",
                ),
                secondary_y=True,
            )
            fig_combo.update_layout(title=f"{focus_company}: ESG, Sentiment, and News Flow")
            fig_combo.update_yaxes(title_text="Score", secondary_y=False)
            fig_combo.update_yaxes(title_text="News Count", secondary_y=True)
            apply_dark_layout(fig_combo, height=420)
            st.plotly_chart(fig_combo, use_container_width=True)

        fig_news_price = px.scatter(
            df_filtered,
            x="News_Count",
            y="Daily_Total_Return",
            color="Sentiment_Score",
            facet_col="Company",
            facet_col_wrap=3,
            color_continuous_scale="RdYlGn",
            title="News Count vs Daily Return by Ticker",
        )
        apply_dark_layout(fig_news_price, height=620)
        st.plotly_chart(fig_news_price, use_container_width=True)

    with tabs[4]:
        st.markdown('<div class="section-header">Model Diagnostics</div>', unsafe_allow_html=True)

        try:
            model_results = run_quick_models(model_input)
            tier_name = st.selectbox("Feature Tier", list(model_results.keys()), key="model_tier_dashboard")
            res = model_results[tier_name]

            metric_cols = st.columns(4)
            with metric_cols[0]:
                metric_card("LR RMSE", f"{res['metrics']['LR_RMSE']:.3f}", "Linear Regression")
            with metric_cols[1]:
                metric_card("XGB RMSE", f"{res['metrics']['XGB_RMSE']:.3f}", "XGBoost")
            with metric_cols[2]:
                metric_card("LR R²", f"{res['metrics']['LR_R2']:.4f}", "Linear Regression")
            with metric_cols[3]:
                metric_card("XGB R²", f"{res['metrics']['XGB_R2']:.4f}", "XGBoost")

            company_mask = res["companies_test"] == focus_company
            if company_mask.sum() > 0:
                y_actual = res["y_test"][company_mask]
                y_lr = res["lr_pred"][company_mask]
                y_xgb = res["xgb_pred"][company_mask]
                dates = res["dates_test"][company_mask]

                fig_pred = go.Figure()
                fig_pred.add_trace(
                    go.Scatter(x=dates, y=y_actual, name="Actual", line=dict(color="#44BBA4", width=2.6))
                )
                fig_pred.add_trace(
                    go.Scatter(
                        x=dates,
                        y=y_lr,
                        name="Linear Regression",
                        line=dict(color="#F18F01", width=1.8, dash="dot"),
                    )
                )
                fig_pred.add_trace(
                    go.Scatter(
                        x=dates,
                        y=y_xgb,
                        name="XGBoost",
                        line=dict(color="#2E86AB", width=1.9, dash="dash"),
                    )
                )
                fig_pred.update_layout(
                    title=(
                        f"Prediction Trace For {focus_company}<br>"
                        f"<sup>Test window starts {pd.Timestamp(res['split_date']).strftime('%Y-%m-%d')}</sup>"
                    ),
                    xaxis_title="Date",
                    yaxis_title="Close Price",
                )
                apply_dark_layout(fig_pred, height=430)
                st.plotly_chart(fig_pred, use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                residual_frame = res["residual_frame"].copy()
                residual_frame = residual_frame[residual_frame["Company"].isin(selected_companies)]
                fig_residual = px.histogram(
                    residual_frame,
                    x="Residual",
                    color="Company",
                    nbins=50,
                    barmode="overlay",
                    opacity=0.6,
                    title="XGBoost Residual Distribution",
                )
                apply_dark_layout(fig_residual, height=360)
                st.plotly_chart(fig_residual, use_container_width=True)

            with col2:
                ticker_residuals = res["per_ticker"].copy()
                ticker_residuals = ticker_residuals[ticker_residuals["Company"].isin(selected_companies)]
                fig_rank = px.bar(
                    ticker_residuals.sort_values("Residual_Abs_Mean"),
                    x="Residual_Abs_Mean",
                    y="Company",
                    orientation="h",
                    color="Residual_Abs_Mean",
                    color_continuous_scale="YlOrRd",
                    title="Average Absolute Residual By Ticker",
                )
                apply_dark_layout(fig_rank, height=360)
                st.plotly_chart(fig_rank, use_container_width=True)

            top_importance = res["importance"].head(top_feature_count)
            fig_imp = px.bar(
                top_importance.sort_values("Importance_Pct"),
                x="Importance_Pct",
                y="Feature",
                orientation="h",
                color="Importance_Pct",
                color_continuous_scale="Viridis",
                title=f"Top {top_feature_count} XGBoost Features",
            )
            apply_dark_layout(fig_imp, height=max(360, top_feature_count * 28))
            st.plotly_chart(fig_imp, use_container_width=True)

            category_df = build_category_importance(res["importance"])
            category_df = category_df[category_df["Importance"] > 0]
            if len(category_df) > 1:
                fig_category = px.pie(
                    category_df,
                    names="Category",
                    values="Importance",
                    title="Feature Category Contribution",
                    color_discrete_sequence=["#2E86AB", "#44BBA4", "#F18F01", "#A23B72"],
                )
                apply_dark_layout(fig_category, height=360)
                st.plotly_chart(fig_category, use_container_width=True)

        except Exception as exc:
            st.warning(f"Model diagnostics unavailable: {exc}")

        if metrics_df is not None:
            st.markdown("##### Saved Full-Pipeline Metrics")
            st.dataframe(
                metrics_df.style.format(
                    {
                        "RMSE": "{:.4f}",
                        "MAE": "{:.4f}",
                        "R2_Score": "{:.4f}",
                        "Directional_Accuracy": "{:.2f}%",
                    }
                ),
                use_container_width=True,
                height=260,
            )

    with tabs[5]:
        st.markdown('<div class="section-header">Explorer And Downloads</div>', unsafe_allow_html=True)

        explorer_cols = st.columns(3)
        with explorer_cols[0]:
            metric_card("Rows In View", f"{len(df_filtered):,}", "Filtered observations")
        with explorer_cols[1]:
            metric_card("Tickers In View", f"{df_filtered['Company'].nunique()}", "Current comparison set")
        with explorer_cols[2]:
            metric_card(
                "Missing Cells",
                f"{int(df_filtered.isna().sum().sum()):,}",
                "Null values in filtered dataset",
            )

        numeric_corr = (
            df_filtered.select_dtypes(include=[np.number]).corr(numeric_only=True)[TARGET]
            .drop(TARGET)
            .sort_values(key=lambda x: x.abs(), ascending=False)
            .head(12)
            .reset_index()
        )
        numeric_corr.columns = ["Feature", "Correlation"]
        fig_corr = px.bar(
            numeric_corr.sort_values("Correlation"),
            x="Correlation",
            y="Feature",
            orientation="h",
            color="Correlation",
            color_continuous_scale="Tealrose",
            title="Top Correlations With Close Price",
        )
        apply_dark_layout(fig_corr, height=390)
        st.plotly_chart(fig_corr, use_container_width=True)

        st.markdown("##### Filtered Dataset Preview")
        st.dataframe(df_filtered.head(250), use_container_width=True, height=320)

        download_cols = st.columns(2)
        with download_cols[0]:
            st.download_button(
                "Download Filtered Dashboard View",
                data=df_filtered.to_csv(index=False).encode("utf-8"),
                file_name="dashboard_filtered_view.csv",
                mime="text/csv",
            )
        with download_cols[1]:
            if metrics_df is not None:
                st.download_button(
                    "Download Model Metrics",
                    data=metrics_df.to_csv(index=False).encode("utf-8"),
                    file_name="dashboard_model_metrics.csv",
                    mime="text/csv",
                )

    st.markdown(
        """
        <div style="text-align: center; padding: 28px 0 10px 0; color: #7b8794;">
            <hr style="border-color: rgba(255,255,255,0.05);">
            <p style="font-size: 12px; color: #7b8794;">
                London Market intelligence dashboard | workbook-derived financial, ESG, and news analysis
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
