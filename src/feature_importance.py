"""
Feature importance analysis for the workbook-based London market dataset.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import xgboost as xgb
import os
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (  # noqa: E402
    COLOR_PALETTE,
    CORE_FEATURES,
    ESG_FEATURES,
    FIGURE_DPI,
    OUTPUT_DIR,
    SENTIMENT_FEATURES,
)


def get_xgboost_feature_importance(model, feature_names, importance_type='weight'):
    """
    Extract feature importance from XGBoost model.

    Args:
        model: Trained XGBoost model
        feature_names: List of feature names
        importance_type: 'weight', 'gain', or 'cover'

    Returns:
        DataFrame with feature importances sorted by importance
    """
    importance = model.feature_importances_

    importance_df = pd.DataFrame({
        'Feature': feature_names[:len(importance)],
        'Importance': importance
    }).sort_values('Importance', ascending=False)

    # Normalize
    importance_df['Importance_Normalized'] = (
        importance_df['Importance'] / importance_df['Importance'].sum() * 100
    )

    return importance_df


def plot_feature_importance_single(importance_df, title, save_path=None, top_n=15):
    """Plot feature importance for a single model."""
    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.4)))

    top = importance_df.head(top_n)

    colors = [COLOR_PALETTE[i % len(COLOR_PALETTE)] for i in range(len(top))]

    bars = ax.barh(range(len(top)), top['Importance_Normalized'].values,
                   color=colors, alpha=0.85, edgecolor='white')

    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top['Feature'].values)
    ax.invert_yaxis()

    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Importance (%)')

    # Add value labels
    for bar, val in zip(bars, top['Importance_Normalized'].values):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=FIGURE_DPI, bbox_inches='tight')
        print(f"  ✓ Saved: {save_path}")
    plt.close()
    return fig


def plot_feature_importance_comparison(model_results, save=True):
    """
    Generate feature importance visualizations for all XGBoost models.
    """
    print("\n--- Feature Importance Analysis ---")

    xgb_models = {}
    for name, result in model_results.items():
        if result is None:
            continue
        if result['algorithm'] == 'XGBoost' and 'feature_names' in result:
            xgb_models[name] = result

    if not xgb_models:
        print("  ⚠ No XGBoost models found for feature importance analysis")
        return {}

    all_importances = {}

    # Individual plots
    for name, result in xgb_models.items():
        model = result['model']
        feature_names = result['feature_names']
        tier = result['feature_set']

        importance_df = get_xgboost_feature_importance(model, feature_names)
        all_importances[name] = importance_df

        save_path = os.path.join(
            OUTPUT_DIR,
            f'feature_importance_{tier.lower().replace(" ", "_").replace("+", "plus")}.png'
        )
        plot_feature_importance_single(
            importance_df,
            f'Feature Importance - {tier}',
            save_path=save_path if save else None
        )

    # Comparison plot
    if len(xgb_models) > 1:
        fig, axes = plt.subplots(1, len(xgb_models),
                                 figsize=(8 * len(xgb_models), 8))
        if len(xgb_models) == 1:
            axes = [axes]

        fig.suptitle('XGBoost Feature Importance Comparison',
                     fontsize=18, fontweight='bold')

        for idx, (name, result) in enumerate(xgb_models.items()):
            ax = axes[idx]
            importance_df = all_importances[name]
            top = importance_df.head(10)

            colors = [COLOR_PALETTE[i % len(COLOR_PALETTE)] for i in range(len(top))]
            ax.barh(range(len(top)), top['Importance_Normalized'].values,
                    color=colors, alpha=0.85, edgecolor='white')

            ax.set_yticks(range(len(top)))
            ax.set_yticklabels(top['Feature'].values, fontsize=9)
            ax.invert_yaxis()
            ax.set_title(result['feature_set'], fontsize=13, fontweight='bold')
            ax.set_xlabel('Importance (%)')

        plt.tight_layout()
        if save:
            path = os.path.join(OUTPUT_DIR, 'feature_importance_comparison.png')
            plt.savefig(path, dpi=FIGURE_DPI, bbox_inches='tight')
            print(f"  ✓ Saved: {path}")
        plt.close()

    print(f"\n✓ Feature importance analysis complete for {len(xgb_models)} models")
    return all_importances


def analyze_feature_categories(importance_df, feature_categories=None):
    """
    Analyze importance by feature category (Financial, ESG, Sentiment, Engineered).
    """
    if feature_categories is None:
        feature_categories = {
            'Core': CORE_FEATURES,
            'ESG': ESG_FEATURES,
            'News': SENTIMENT_FEATURES,
            'Price History': [],
        }

    category_importance = {}
    for cat, features in feature_categories.items():
        if cat == 'Price History':
            mask = importance_df['Feature'].str.contains(
                'Lag_|MA_|Volatility_|Return_', regex=True
            )
        else:
            mask = importance_df['Feature'].isin(features)

        cat_total = importance_df.loc[mask, 'Importance_Normalized'].sum()
        category_importance[cat] = cat_total

    return category_importance


if __name__ == "__main__":
    print("Run this module through main.py for full feature importance analysis.")
