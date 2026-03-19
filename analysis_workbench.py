"""
Interactive analysis workbench for the London market workbook dataset.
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
    PROCESSED_DATA_FILE,
    RAW_DATA_FILE,
    SENTIMENT_FEATURES,
    TARGET,
    WORKBOOK_FILE,
)
from src.app_data import load_data, load_model_metrics, run_quick_models  # noqa: E402


st.set_page_config(
    page_title="London Market Analysis Workbench",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    :root {
        --paper: #f5efe3;
        --sand: #efe2c5;
        --ink: #1f2933;
        --muted: #5f6c7b;
        --teal: #0f766e;
        --sea: #2b6777;
        --rust: #b45309;
        --berry: #9f4b59;
        --line: rgba(31, 41, 51, 0.12);
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(15, 118, 110, 0.14), transparent 30%),
            radial-gradient(circle at top right, rgba(180, 83, 9, 0.14), transparent 28%),
            linear-gradient(180deg, #faf5eb 0%, #f4ede0 48%, #efe7d8 100%);
        color: var(--ink);
    }

    .main, .stApp {
        font-family: "Optima", "Avenir Next", "Segoe UI", sans-serif;
    }

    h1, h2, h3 {
        color: var(--ink) !important;
        letter-spacing: -0.02em;
    }

    .main .block-container {
        padding-top: 1.2rem;
        padding-bottom: 1.5rem;
    }

    .hero-shell {
        display: grid;
        grid-template-columns: 1.6fr 1fr;
        gap: 18px;
        margin-bottom: 16px;
    }

    .hero-card {
        background: rgba(255,255,255,0.72);
        border: 1px solid var(--line);
        border-radius: 22px;
        padding: 24px 26px;
        box-shadow: 0 18px 45px rgba(31, 41, 51, 0.08);
        backdrop-filter: blur(12px);
    }

    .hero-title {
        font-size: 34px;
        font-weight: 700;
        line-height: 1.05;
        margin: 0 0 10px 0;
    }

    .hero-copy {
        font-size: 15px;
        line-height: 1.7;
        color: var(--muted);
        margin: 0;
    }

    .tag-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 16px;
    }

    .tag {
        background: rgba(15, 118, 110, 0.09);
        color: var(--teal);
        border: 1px solid rgba(15, 118, 110, 0.18);
        border-radius: 999px;
        padding: 7px 12px;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }

    .stat-card {
        background: rgba(255,255,255,0.68);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 18px 18px;
        min-height: 118px;
        box-shadow: 0 12px 26px rgba(31, 41, 51, 0.05);
    }

    .stat-label {
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-size: 11px;
        margin: 0 0 10px 0;
    }

    .stat-value {
        color: var(--ink);
        font-size: 30px;
        font-weight: 700;
        margin: 0 0 6px 0;
    }

    .stat-note {
        color: var(--muted);
        font-size: 13px;
        margin: 0;
    }

    .section-band {
        background: linear-gradient(90deg, rgba(15, 118, 110, 0.14), rgba(255,255,255,0));
        border-left: 4px solid var(--teal);
        border-radius: 0 10px 10px 0;
        padding: 10px 14px;
        margin: 14px 0 14px 0;
        font-size: 17px;
        font-weight: 700;
        color: var(--ink);
    }

    .side-note {
        background: rgba(255,255,255,0.6);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 14px;
        line-height: 1.65;
        color: var(--muted);
        font-size: 13px;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(255,255,255,0.94), rgba(243,236,223,0.98));
    }
</style>
""",
    unsafe_allow_html=True,
)


def render_stat_card(label, value, note):
    st.markdown(
        f"""
        <div class="stat-card">
            <p class="stat-label">{label}</p>
            <p class="stat-value">{value}</p>
            <p class="stat-note">{note}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def filtered_panel(df, tickers, date_range):
    if len(date_range) == 2:
        mask = (
            (df[DATE_COLUMN] >= pd.Timestamp(date_range[0]))
            & (df[DATE_COLUMN] <= pd.Timestamp(date_range[1]))
        )
        df = df[mask].copy()
    if tickers:
        df = df[df["Company"].isin(tickers)].copy()
    return df.sort_values(["Company", DATE_COLUMN]).reset_index(drop=True)


def build_leaderboard(df):
    grouped = (
        df.groupby("Company", as_index=False)
        .agg(
            Latest_Close=(TARGET, "last"),
            Start_Close=(TARGET, "first"),
            Mean_Close=(TARGET, "mean"),
            Price_Volatility=(TARGET, "std"),
            ESG_Combined=("ESG_Combined", "mean"),
            Sentiment_Score=("Sentiment_Score", "mean"),
            News_Count=("News_Count", "sum"),
        )
    )
    grouped["Period_Return_Pct"] = (
        (grouped["Latest_Close"] - grouped["Start_Close"])
        / grouped["Start_Close"].replace(0, np.nan)
        * 100
    )
    grouped["Volatility_Pct"] = (
        grouped["Price_Volatility"] / grouped["Mean_Close"].replace(0, np.nan) * 100
    )
    return grouped.sort_values("Period_Return_Pct", ascending=False).reset_index(drop=True)


def main():
    df, data_type = load_data()
    if df is None:
        st.error("No processed dataset found. Run `python main.py` first.")
        return

    full_df = df.copy()
    available_tickers = sorted(full_df["Company"].unique())

    with st.sidebar:
        st.markdown("### Workbench Controls")
        selected_tickers = st.multiselect(
            "Tickers",
            available_tickers,
            default=available_tickers[:6],
        )
        focus_ticker = st.selectbox("Focus Ticker", available_tickers, index=0)
        date_range = st.date_input(
            "Date Range",
            value=(full_df[DATE_COLUMN].min(), full_df[DATE_COLUMN].max()),
            min_value=full_df[DATE_COLUMN].min(),
            max_value=full_df[DATE_COLUMN].max(),
        )
        factor_candidates = [
            col for col in full_df.select_dtypes(include=[np.number]).columns if col != TARGET
        ]
        factor_x = st.selectbox("Factor X", factor_candidates, index=0)
        factor_y = st.selectbox(
            "Factor Y",
            factor_candidates,
            index=min(10, len(factor_candidates) - 1),
        )
        st.markdown("---")
        st.markdown(
            f"""
            <div class="side-note">
                <strong>Source workbook</strong><br>
                {os.path.basename(WORKBOOK_FILE)}<br><br>
                <strong>Data mode</strong><br>
                {data_type}<br><br>
                <strong>Apps</strong><br>
                Dashboard: <code>streamlit run dashboard.py</code><br>
                Workbench: <code>streamlit run analysis_workbench.py</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not selected_tickers:
        selected_tickers = available_tickers

    df_filtered = filtered_panel(full_df, selected_tickers, date_range)
    focus_data = df_filtered[df_filtered["Company"] == focus_ticker].copy()

    leaderboard = build_leaderboard(df_filtered)
    avg_close = df_filtered[TARGET].mean()
    avg_esg = df_filtered["ESG_Combined"].mean() if "ESG_Combined" in df_filtered else 0.0
    avg_sentiment = df_filtered["Sentiment_Score"].mean() if "Sentiment_Score" in df_filtered else 0.0
    total_news = df_filtered["News_Count"].sum() if "News_Count" in df_filtered else 0.0
    best_ticker = leaderboard.iloc[0]["Company"] if not leaderboard.empty else "N/A"
    volatile_ticker = (
        leaderboard.sort_values("Volatility_Pct", ascending=False).iloc[0]["Company"]
        if not leaderboard.empty
        else "N/A"
    )

    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="hero-card">
                <p class="hero-title">Analysis Workbench</p>
                <p class="hero-copy">
                    A deeper research view for the London market workbook. Compare tickers,
                    inspect factor relationships, review model diagnostics, and audit the
                    processed panel without leaving the app.
                </p>
                <div class="tag-row">
                    <span class="tag">Workbook Only</span>
                    <span class="tag">{DATASET_NAME}</span>
                    <span class="tag">{len(selected_tickers)} tickers in view</span>
                    <span class="tag">{df_filtered[DATE_COLUMN].min().strftime('%Y-%m-%d')} to {df_filtered[DATE_COLUMN].max().strftime('%Y-%m-%d')}</span>
                </div>
            </div>
            <div class="hero-card">
                <p class="hero-title" style="font-size: 24px;">Data Footprint</p>
                <p class="hero-copy">
                    Raw file: <code>{os.path.basename(RAW_DATA_FILE)}</code><br>
                    Processed file: <code>{os.path.basename(PROCESSED_DATA_FILE)}</code><br>
                    Rows in current view: <strong>{len(df_filtered):,}</strong><br>
                    Numeric fields: <strong>{df_filtered.select_dtypes(include=[np.number]).shape[1]}</strong>
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    stat_cols = st.columns(5)
    with stat_cols[0]:
        render_stat_card("Average Close", f"{avg_close:.2f}", "Mean close price in the current view")
    with stat_cols[1]:
        render_stat_card("Average ESG", f"{avg_esg:.2f}", "Mean combined ESG score")
    with stat_cols[2]:
        render_stat_card("Average Sentiment", f"{avg_sentiment:+.3f}", "Mean news sentiment score")
    with stat_cols[3]:
        render_stat_card("Total News", f"{int(total_news):,}", "Aggregated article count")
    with stat_cols[4]:
        render_stat_card("Market Leaders", f"{best_ticker}", f"Most volatile: {volatile_ticker}")

    tabs = st.tabs(
        [
            "Market Deck",
            "Ticker Lab",
            "Factor Studio",
            "Signal Studio",
            "Model Lab",
            "Data Room",
        ]
    )

    with tabs[0]:
        st.markdown('<div class="section-band">Market Deck</div>', unsafe_allow_html=True)

        normalized = df_filtered.copy()
        normalized["Normalized_Close"] = normalized.groupby("Company")[TARGET].transform(
            lambda x: (x / x.iloc[0]) * 100 if len(x) else x
        )
        fig_norm = px.line(
            normalized,
            x=DATE_COLUMN,
            y="Normalized_Close",
            color="Company",
            title="Normalized Price Performance",
            template="plotly_white",
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        fig_norm.update_layout(
            height=430,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.45)",
            font=dict(color="#1f2933"),
            legend_title_text="Ticker",
        )
        st.plotly_chart(fig_norm, use_container_width=True)

        col1, col2 = st.columns([1.2, 1])
        with col1:
            monthly = df_filtered.copy()
            monthly["YearMonth"] = monthly[DATE_COLUMN].dt.to_period("M").astype(str)
            monthly_heatmap = monthly.pivot_table(
                values="Daily_Total_Return",
                index="Company",
                columns="YearMonth",
                aggfunc="mean",
            )
            fig_heat = px.imshow(
                monthly_heatmap,
                aspect="auto",
                color_continuous_scale="BrBG",
                origin="lower",
                title="Average Monthly Return Heatmap",
                labels={"color": "Return"},
            )
            fig_heat.update_layout(
                height=380,
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#1f2933"),
            )
            st.plotly_chart(fig_heat, use_container_width=True)

        with col2:
            leaderboard_display = leaderboard[
                [
                    "Company",
                    "Period_Return_Pct",
                    "Volatility_Pct",
                    "ESG_Combined",
                    "Sentiment_Score",
                    "News_Count",
                ]
            ].copy()
            st.dataframe(
                leaderboard_display.style.format(
                    {
                        "Period_Return_Pct": "{:+.2f}%",
                        "Volatility_Pct": "{:.2f}%",
                        "ESG_Combined": "{:.2f}",
                        "Sentiment_Score": "{:+.3f}",
                        "News_Count": "{:,.0f}",
                    }
                ),
                use_container_width=True,
                height=380,
            )

    with tabs[1]:
        st.markdown('<div class="section-band">Ticker Lab</div>', unsafe_allow_html=True)

        if focus_data.empty:
            st.info("The focus ticker has no records in the current filter window.")
        else:
            focus_plot = focus_data.copy()
            esg_series = focus_plot["ESG_Combined"]
            if esg_series.max() != esg_series.min():
                focus_plot["ESG_Combined_Scaled"] = (
                    (esg_series - esg_series.min()) / (esg_series.max() - esg_series.min()) * 2 - 1
                )
            else:
                focus_plot["ESG_Combined_Scaled"] = 0.0

            fig_candle = make_subplots(
                rows=3,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.04,
                row_heights=[0.5, 0.22, 0.28],
            )
            fig_candle.add_trace(
                go.Candlestick(
                    x=focus_plot[DATE_COLUMN],
                    open=focus_plot["Open_Price"],
                    high=focus_plot["High_Price"],
                    low=focus_plot["Low_Price"],
                    close=focus_plot[TARGET],
                    name="OHLC",
                    increasing_line_color="#0f766e",
                    decreasing_line_color="#b45309",
                ),
                row=1,
                col=1,
            )
            fig_candle.add_trace(
                go.Bar(
                    x=focus_plot[DATE_COLUMN],
                    y=focus_plot["Volume"],
                    name="Volume",
                    marker_color="#2b6777",
                    opacity=0.55,
                ),
                row=2,
                col=1,
            )
            fig_candle.add_trace(
                go.Scatter(
                    x=focus_plot[DATE_COLUMN],
                    y=focus_plot["Sentiment_Score"],
                    name="Sentiment",
                    line=dict(color="#9f4b59", width=2),
                ),
                row=3,
                col=1,
            )
            fig_candle.add_trace(
                go.Scatter(
                    x=focus_plot[DATE_COLUMN],
                    y=focus_plot["ESG_Combined_Scaled"],
                    name="ESG Combined (scaled)",
                    line=dict(color="#0f766e", width=2, dash="dot"),
                ),
                row=3,
                col=1,
            )
            fig_candle.update_layout(
                title=f"{focus_ticker}: Price, Volume, Sentiment, and ESG",
                height=760,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,0.45)",
                font=dict(color="#1f2933"),
                xaxis_rangeslider_visible=False,
            )
            st.plotly_chart(fig_candle, use_container_width=True)

            focus_stats = st.columns(4)
            with focus_stats[0]:
                render_stat_card("Latest Close", f"{focus_data[TARGET].iloc[-1]:.2f}", "Most recent close")
            with focus_stats[1]:
                render_stat_card(
                    "20D Avg Volume",
                    f"{focus_data['Volume'].tail(20).mean():,.0f}",
                    "Rolling liquidity proxy",
                )
            with focus_stats[2]:
                render_stat_card(
                    "Mean Sentiment",
                    f"{focus_data['Sentiment_Score'].mean():+.3f}",
                    "News tone across selected window",
                )
            with focus_stats[3]:
                render_stat_card(
                    "Mean ESG",
                    f"{focus_data['ESG_Combined'].mean():.2f}",
                    "Average combined ESG score",
                )

    with tabs[2]:
        st.markdown('<div class="section-band">Factor Studio</div>', unsafe_allow_html=True)

        col1, col2 = st.columns([1.1, 0.9])
        with col1:
            fig_scatter = px.scatter(
                df_filtered,
                x=factor_x,
                y=TARGET,
                color="Company",
                size="News_Count" if "News_Count" in df_filtered.columns else None,
                hover_data=[DATE_COLUMN],
                title=f"{factor_x} vs Close Price",
                template="plotly_white",
                color_discrete_sequence=px.colors.qualitative.Safe,
            )
            fig_scatter.update_layout(
                height=450,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,0.45)",
                font=dict(color="#1f2933"),
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        with col2:
            numeric_cols = df_filtered.select_dtypes(include=[np.number]).columns.tolist()
            corr = (
                df_filtered[numeric_cols]
                .corr(numeric_only=True)[TARGET]
                .drop(labels=[TARGET])
                .sort_values(key=lambda x: x.abs(), ascending=False)
                .head(12)
                .reset_index()
            )
            corr.columns = ["Feature", "Correlation"]
            fig_corr = px.bar(
                corr.sort_values("Correlation"),
                x="Correlation",
                y="Feature",
                orientation="h",
                title="Top Feature Correlations with Close Price",
                color="Correlation",
                color_continuous_scale="Tealrose",
                template="plotly_white",
            )
            fig_corr.update_layout(
                height=450,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,0.45)",
                font=dict(color="#1f2933"),
            )
            st.plotly_chart(fig_corr, use_container_width=True)

        factor_bins = pd.qcut(
            df_filtered[factor_y].rank(method="first"),
            q=min(4, len(df_filtered)),
            labels=["Q1", "Q2", "Q3", "Q4"][: min(4, len(df_filtered))],
        )
        box_df = df_filtered.copy()
        box_df["Factor_Bucket"] = factor_bins.astype(str)
        fig_box = px.box(
            box_df,
            x="Factor_Bucket",
            y=TARGET,
            color="Factor_Bucket",
            points="outliers",
            title=f"Close Price Distribution Across {factor_y} Buckets",
            template="plotly_white",
            color_discrete_sequence=["#2b6777", "#0f766e", "#b45309", "#9f4b59"],
        )
        fig_box.update_layout(
            height=360,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.45)",
            font=dict(color="#1f2933"),
            showlegend=False,
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with tabs[3]:
        st.markdown('<div class="section-band">Signal Studio</div>', unsafe_allow_html=True)

        signal_cols = st.columns(2)
        with signal_cols[0]:
            ticker_signal = (
                df_filtered.groupby("Company", as_index=False)[
                    ["Sentiment_Score", "ESG_Combined", "News_Count"]
                ]
                .mean()
                .sort_values("Sentiment_Score", ascending=False)
            )
            fig_bubble = px.scatter(
                ticker_signal,
                x="ESG_Combined",
                y="Sentiment_Score",
                size="News_Count",
                color="Company",
                title="Ticker Signal Map: ESG vs Sentiment",
                template="plotly_white",
                color_discrete_sequence=px.colors.qualitative.Safe,
            )
            fig_bubble.update_layout(
                height=430,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,0.45)",
                font=dict(color="#1f2933"),
            )
            st.plotly_chart(fig_bubble, use_container_width=True)

        with signal_cols[1]:
            signal_frame = focus_data[
                [
                    DATE_COLUMN,
                    "Sentiment_Positive_Mean",
                    "Sentiment_Negative_Mean",
                    "Sentiment_Neutral_Mean",
                ]
            ].melt(id_vars=DATE_COLUMN, var_name="Signal", value_name="Score")
            fig_signal = px.line(
                signal_frame,
                x=DATE_COLUMN,
                y="Score",
                color="Signal",
                title=f"News Tone Composition for {focus_ticker}",
                template="plotly_white",
                color_discrete_sequence=["#0f766e", "#b45309", "#2b6777"],
            )
            fig_signal.update_layout(
                height=430,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,0.45)",
                font=dict(color="#1f2933"),
            )
            st.plotly_chart(fig_signal, use_container_width=True)

        if not focus_data.empty:
            fig_combo = make_subplots(specs=[[{"secondary_y": True}]])
            fig_combo.add_trace(
                go.Scatter(
                    x=focus_data[DATE_COLUMN],
                    y=focus_data[TARGET],
                    name="Close Price",
                    line=dict(color="#1f2933", width=2.5),
                ),
                secondary_y=False,
            )
            fig_combo.add_trace(
                go.Scatter(
                    x=focus_data[DATE_COLUMN],
                    y=focus_data["Sentiment_Score"],
                    name="Sentiment Score",
                    line=dict(color="#9f4b59", width=2),
                ),
                secondary_y=True,
            )
            fig_combo.add_trace(
                go.Bar(
                    x=focus_data[DATE_COLUMN],
                    y=focus_data["News_Count"],
                    name="News Count",
                    marker_color="rgba(15,118,110,0.35)",
                ),
                secondary_y=True,
            )
            fig_combo.update_layout(
                title=f"{focus_ticker}: Price vs News Pulse",
                height=400,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(255,255,255,0.45)",
                font=dict(color="#1f2933"),
            )
            fig_combo.update_yaxes(title_text="Close Price", secondary_y=False)
            fig_combo.update_yaxes(title_text="Sentiment / News", secondary_y=True)
            st.plotly_chart(fig_combo, use_container_width=True)

    with tabs[4]:
        st.markdown('<div class="section-band">Model Lab</div>', unsafe_allow_html=True)
        try:
            model_results = run_quick_models(full_df)
            tier_name = st.selectbox("Model Tier", list(model_results.keys()), key="workbench_tier")
            res = model_results[tier_name]
            test_frame = res["residual_frame"].copy()
            test_frame = filtered_panel(test_frame, selected_tickers, date_range)
            test_frame = test_frame[test_frame["Company"].isin(selected_tickers)]

            metric_cols = st.columns(4)
            with metric_cols[0]:
                render_stat_card("LR RMSE", f"{res['metrics']['LR_RMSE']:.3f}", "Full test window")
            with metric_cols[1]:
                render_stat_card("XGB RMSE", f"{res['metrics']['XGB_RMSE']:.3f}", "Full test window")
            with metric_cols[2]:
                render_stat_card("LR R²", f"{res['metrics']['LR_R2']:.4f}", "Full test window")
            with metric_cols[3]:
                render_stat_card("XGB R²", f"{res['metrics']['XGB_R2']:.4f}", "Full test window")

            if not test_frame.empty:
                focus_test = test_frame[test_frame["Company"] == focus_ticker].copy()
                if not focus_test.empty:
                    fig_model = go.Figure()
                    fig_model.add_trace(
                        go.Scatter(
                            x=focus_test[DATE_COLUMN],
                            y=focus_test["Actual"],
                            name="Actual",
                            line=dict(color="#1f2933", width=2.5),
                        )
                    )
                    fig_model.add_trace(
                        go.Scatter(
                            x=focus_test[DATE_COLUMN],
                            y=focus_test["Linear_Regression"],
                            name="Linear Regression",
                            line=dict(color="#b45309", width=1.7, dash="dot"),
                        )
                    )
                    fig_model.add_trace(
                        go.Scatter(
                            x=focus_test[DATE_COLUMN],
                            y=focus_test["XGBoost"],
                            name="XGBoost",
                            line=dict(color="#0f766e", width=1.9, dash="dash"),
                        )
                    )
                    fig_model.update_layout(
                        title=(
                            f"Prediction Trace for {focus_ticker}"
                            f"<br><sup>Model split starts {pd.Timestamp(res['split_date']).strftime('%Y-%m-%d')}</sup>"
                        ),
                        height=430,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(255,255,255,0.45)",
                        font=dict(color="#1f2933"),
                    )
                    st.plotly_chart(fig_model, use_container_width=True)

                col1, col2 = st.columns([1.05, 0.95])
                with col1:
                    residual_rank = res["per_ticker"].copy()
                    residual_rank = residual_rank[residual_rank["Company"].isin(selected_tickers)]
                    fig_resid = px.bar(
                        residual_rank.sort_values("Residual_Abs_Mean"),
                        x="Residual_Abs_Mean",
                        y="Company",
                        orientation="h",
                        color="Residual_Abs_Mean",
                        color_continuous_scale="YlOrBr",
                        title="Average Absolute XGBoost Residual by Ticker",
                        template="plotly_white",
                    )
                    fig_resid.update_layout(
                        height=400,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(255,255,255,0.45)",
                        font=dict(color="#1f2933"),
                    )
                    st.plotly_chart(fig_resid, use_container_width=True)

                with col2:
                    top = res["importance"].head(14)
                    fig_imp = px.bar(
                        top.sort_values("Importance_Pct"),
                        x="Importance_Pct",
                        y="Feature",
                        orientation="h",
                        color="Importance_Pct",
                        color_continuous_scale="Tealgrn",
                        title="Top XGBoost Features",
                        template="plotly_white",
                    )
                    fig_imp.update_layout(
                        height=400,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(255,255,255,0.45)",
                        font=dict(color="#1f2933"),
                    )
                    st.plotly_chart(fig_imp, use_container_width=True)
        except Exception as exc:
            st.warning(f"Model lab unavailable: {exc}")

    with tabs[5]:
        st.markdown('<div class="section-band">Data Room</div>', unsafe_allow_html=True)
        quality_cols = st.columns(3)
        with quality_cols[0]:
            render_stat_card(
                "Missing Cells",
                f"{int(df_filtered.isna().sum().sum()):,}",
                "Null count within current filtered dataset",
            )
        with quality_cols[1]:
            render_stat_card(
                "Unique Dates",
                f"{df_filtered[DATE_COLUMN].nunique():,}",
                "Distinct trading days in view",
            )
        with quality_cols[2]:
            render_stat_card(
                "Feature Count",
                f"{df_filtered.shape[1]}",
                "Columns available in the processed panel",
            )

        numeric_summary = df_filtered.select_dtypes(include=[np.number]).describe().T.reset_index()
        numeric_summary = numeric_summary.rename(columns={"index": "Feature"})
        st.dataframe(
            numeric_summary[["Feature", "mean", "std", "min", "25%", "50%", "75%", "max"]]
            .style.format("{:.4f}", subset=["mean", "std", "min", "25%", "50%", "75%", "max"]),
            use_container_width=True,
            height=320,
        )

        preview_cols = st.columns([1, 1])
        with preview_cols[0]:
            st.markdown("#### Filtered Dataset Preview")
            st.dataframe(df_filtered.head(200), use_container_width=True, height=260)
            st.download_button(
                "Download Filtered CSV",
                data=df_filtered.to_csv(index=False).encode("utf-8"),
                file_name="filtered_analysis_view.csv",
                mime="text/csv",
            )
        with preview_cols[1]:
            metrics_df = load_model_metrics()
            st.markdown("#### Model Metrics Snapshot")
            if metrics_df is not None:
                st.dataframe(metrics_df, use_container_width=True, height=260)
                st.download_button(
                    "Download Metrics CSV",
                    data=metrics_df.to_csv(index=False).encode("utf-8"),
                    file_name="model_metrics_snapshot.csv",
                    mime="text/csv",
                )
            else:
                st.info("Run `python main.py` to generate model metrics.")


if __name__ == "__main__":
    main()
