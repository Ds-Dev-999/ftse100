"""
Model evaluation utilities for the London market workbook pipeline.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OUTPUT_DIR, COLOR_PALETTE, FIGURE_DPI


def compute_rmse(y_true, y_pred):
    """Root Mean Square Error."""
    return np.sqrt(mean_squared_error(y_true, y_pred))


def compute_mae(y_true, y_pred):
    """Mean Absolute Error."""
    return mean_absolute_error(y_true, y_pred)


def compute_r2(y_true, y_pred):
    """R² Score."""
    return r2_score(y_true, y_pred)


def compute_directional_accuracy(y_true, y_pred):
    """
    Directional Accuracy: percentage of times the predicted direction
    (up or down) matches the actual direction.
    """
    if len(y_true) < 2:
        return 0.0

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    actual_direction = np.sign(np.diff(y_true))
    predicted_direction = np.sign(np.diff(y_pred))

    # Remove zero directions (no change)
    mask = actual_direction != 0
    if mask.sum() == 0:
        return 0.0

    correct = (actual_direction[mask] == predicted_direction[mask]).sum()
    return correct / mask.sum() * 100


def evaluate_model(y_true, y_pred, model_name=""):
    """Compute all evaluation metrics for a single model."""
    metrics = {
        'Model': model_name,
        'RMSE': compute_rmse(y_true, y_pred),
        'MAE': compute_mae(y_true, y_pred),
        'R2_Score': compute_r2(y_true, y_pred),
        'Directional_Accuracy': compute_directional_accuracy(y_true, y_pred),
    }
    return metrics


def evaluate_all_models(model_results):
    """
    Evaluate all models and create comparison table.

    Args:
        model_results: Dict from train_all_models()

    Returns:
        DataFrame with all metrics
    """
    print("=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    all_metrics = []

    for name, result in model_results.items():
        if result is None:
            continue

        y_test = np.asarray(result['y_test'])
        y_pred = np.asarray(result['y_pred_test'])

        # Ensure same length (LSTM may have different length)
        min_len = min(len(y_test), len(y_pred))
        y_test_trimmed = y_test[:min_len]
        y_pred_trimmed = y_pred[:min_len]

        metrics = evaluate_model(y_test_trimmed, y_pred_trimmed, name)
        all_metrics.append(metrics)

        print(f"\n  {name}:")
        print(f"    RMSE:                {metrics['RMSE']:.4f}")
        print(f"    MAE:                 {metrics['MAE']:.4f}")
        print(f"    R² Score:            {metrics['R2_Score']:.4f}")
        print(f"    Directional Accuracy: {metrics['Directional_Accuracy']:.2f}%")

    # Create comparison DataFrame
    metrics_df = pd.DataFrame(all_metrics)

    # Save metrics
    metrics_path = os.path.join(OUTPUT_DIR, 'model_comparison.csv')
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\n✓ Metrics saved to {metrics_path}")

    return metrics_df


def plot_actual_vs_predicted(model_results, save=True):
    """Plot actual vs predicted close prices for all models."""
    print("\n--- Generating Actual vs Predicted Plots ---")

    # Group by algorithm
    algorithms = {}
    for name, result in model_results.items():
        if result is None:
            continue
        algo = result['algorithm']
        if algo not in algorithms:
            algorithms[algo] = []
        algorithms[algo].append((name, result))

    for algo, models in algorithms.items():
        n_models = len(models)
        fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 5))
        if n_models == 1:
            axes = [axes]

        fig.suptitle(f'{algo} - Actual vs Predicted Close Prices',
                     fontsize=16, fontweight='bold')

        for idx, (name, result) in enumerate(models):
            ax = axes[idx]

            y_test = np.asarray(result['y_test'])
            y_pred = np.asarray(result['y_pred_test'])
            min_len = min(len(y_test), len(y_pred))

            ax.plot(range(min_len), y_test[:min_len],
                    label='Actual', color='#2E86AB', linewidth=1.5, alpha=0.8)
            ax.plot(range(min_len), y_pred[:min_len],
                    label='Predicted', color='#C73E1D', linewidth=1.5,
                    alpha=0.8, linestyle='--')

            r2 = compute_r2(y_test[:min_len], y_pred[:min_len])
            rmse = compute_rmse(y_test[:min_len], y_pred[:min_len])

            tier = result['feature_set']
            ax.set_title(f'{tier}\nR²={r2:.3f}, RMSE={rmse:.2f}', fontsize=11)
            ax.set_xlabel('Test Sample Index')
            ax.set_ylabel('Close Price')
            ax.legend()
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save:
            path = os.path.join(OUTPUT_DIR, f'actual_vs_predicted_{algo.lower().replace(" ", "_")}.png')
            plt.savefig(path, dpi=FIGURE_DPI, bbox_inches='tight')
            print(f"  ✓ Saved: {path}")
        plt.close()


def plot_model_comparison_chart(metrics_df, save=True):
    """Plot model comparison bar charts."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Model Performance Comparison', fontsize=18, fontweight='bold')

    metrics_to_plot = [
        ('RMSE', 'Root Mean Square Error', True),
        ('MAE', 'Mean Absolute Error', True),
        ('R2_Score', 'R² Score', False),
        ('Directional_Accuracy', 'Directional Accuracy (%)', False),
    ]

    for idx, (metric, title, lower_better) in enumerate(metrics_to_plot):
        ax = axes[idx // 2, idx % 2]

        # Parse model names for better display
        models = metrics_df['Model'].values
        values = metrics_df[metric].values

        colors = [COLOR_PALETTE[i % len(COLOR_PALETTE)] for i in range(len(models))]

        bars = ax.barh(range(len(models)), values, color=colors, alpha=0.8, edgecolor='white')

        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([m.replace('_', '\n', 1) for m in models], fontsize=8)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xlabel(metric)

        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + max(values) * 0.01, bar.get_y() + bar.get_height()/2,
                    f'{val:.3f}', va='center', fontsize=8)

        # Highlight best
        if lower_better:
            best_idx = np.argmin(values)
        else:
            best_idx = np.argmax(values)
        bars[best_idx].set_edgecolor('gold')
        bars[best_idx].set_linewidth(2)

    plt.tight_layout()
    if save:
        path = os.path.join(OUTPUT_DIR, 'model_comparison_chart.png')
        plt.savefig(path, dpi=FIGURE_DPI, bbox_inches='tight')
        print(f"  ✓ Saved: {path}")
    plt.close()


def plot_scatter_actual_vs_predicted(model_results, save=True):
    """Create scatter plots of actual vs predicted close prices."""
    n_models = sum(1 for r in model_results.values() if r is not None)
    cols = min(3, n_models)
    rows = (n_models + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    fig.suptitle('Actual vs Predicted (Scatter)', fontsize=16, fontweight='bold')

    if n_models == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)

    idx = 0
    for name, result in model_results.items():
        if result is None:
            continue
        row, col = idx // cols, idx % cols
        ax = axes[row, col]

        y_test = np.asarray(result['y_test'])
        y_pred = np.asarray(result['y_pred_test'])
        min_len = min(len(y_test), len(y_pred))

        ax.scatter(y_test[:min_len], y_pred[:min_len],
                  alpha=0.3, s=10, color=COLOR_PALETTE[idx % len(COLOR_PALETTE)])

        # Perfect prediction line
        min_val = min(y_test[:min_len].min(), y_pred[:min_len].min())
        max_val = max(y_test[:min_len].max(), y_pred[:min_len].max())
        ax.plot([min_val, max_val], [min_val, max_val],
                'r--', linewidth=1.5, label='Perfect Prediction')

        r2 = compute_r2(y_test[:min_len], y_pred[:min_len])
        ax.set_title(f'{name}\nR²={r2:.3f}', fontsize=10)
        ax.set_xlabel('Actual')
        ax.set_ylabel('Predicted')
        ax.legend(fontsize=8)
        idx += 1

    # Hide empty subplots
    for i in range(idx, rows * cols):
        r, c = i // cols, i % cols
        axes[r, c].set_visible(False)

    plt.tight_layout()
    if save:
        path = os.path.join(OUTPUT_DIR, 'scatter_actual_vs_predicted.png')
        plt.savefig(path, dpi=FIGURE_DPI, bbox_inches='tight')
        print(f"  ✓ Saved: {path}")
    plt.close()


if __name__ == "__main__":
    print("Run this module through main.py for full model evaluation.")
