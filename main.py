"""
Main pipeline runner for the workbook-only London market system.
"""

import os
import sys
import time
import argparse
import warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))

from config import DATA_DIR, DATE_COLUMN, OUTPUT_DIR, RAW_DATA_FILE, PROCESSED_DATA_FILE


def run_pipeline(steps=None):
    """
    Run the complete ML pipeline.

    Args:
        steps: List of steps to run. If None, runs all steps.
               Options: ['collect', 'preprocess', 'eda', 'train', 'evaluate', 'importance']
    """
    start_time = time.time()

    print("╔" + "═" * 58 + "╗")
    print("║  London Market Stock Prediction - ML Pipeline            ║")
    print("║  Workbook-Only Financial, ESG, and News Data             ║")
    print("╚" + "═" * 58 + "╝")

    all_steps = ['collect', 'preprocess', 'eda', 'train', 'evaluate', 'importance']
    if steps is None:
        steps = all_steps

    model_results = None
    df = None

    # ============================================================
    # STEP 1: Data Collection
    # ============================================================
    if 'collect' in steps:
        print("\n" + "=" * 60)
        print("STEP 1/6: WORKBOOK INGESTION")
        print("=" * 60)
        from src.data_collection import generate_panel_dataset
        df = generate_panel_dataset()
        print(f"\n  Dataset shape: {df.shape}")
        print(f"  Companies: {df['Company'].nunique()}")
    else:
        import pandas as pd
        if os.path.exists(RAW_DATA_FILE):
            df = pd.read_csv(RAW_DATA_FILE, parse_dates=[DATE_COLUMN])
            print(f"\nLoaded existing raw data: {df.shape}")

    # ============================================================
    # STEP 2: Data Preprocessing
    # ============================================================
    if 'preprocess' in steps:
        print("\n" + "=" * 60)
        print("STEP 2/6: DATA PREPROCESSING")
        print("=" * 60)
        from src.data_preprocessing import preprocess_pipeline
        df = preprocess_pipeline(df)
    else:
        import pandas as pd
        if os.path.exists(PROCESSED_DATA_FILE):
            df = pd.read_csv(PROCESSED_DATA_FILE, parse_dates=[DATE_COLUMN])
            print(f"\nLoaded existing processed data: {df.shape}")

    # ============================================================
    # STEP 3: Exploratory Data Analysis
    # ============================================================
    if 'eda' in steps and df is not None:
        print("\n" + "=" * 60)
        print("STEP 3/6: EXPLORATORY DATA ANALYSIS")
        print("=" * 60)
        from src.eda import run_eda
        run_eda(df)

    # ============================================================
    # STEP 4: Model Training
    # ============================================================
    if 'train' in steps and df is not None:
        print("\n" + "=" * 60)
        print("STEP 4/6: MODEL TRAINING")
        print("=" * 60)
        from src.data_preprocessing import get_feature_sets
        from src.models import train_all_models

        feature_sets, df_for_training, scaler = get_feature_sets(df, normalize=False)
        model_results, modeler = train_all_models(df_for_training, feature_sets)

    # ============================================================
    # STEP 5: Model Evaluation
    # ============================================================
    if 'evaluate' in steps and model_results is not None:
        print("\n" + "=" * 60)
        print("STEP 5/6: MODEL EVALUATION")
        print("=" * 60)
        from src.evaluation import (
            evaluate_all_models, plot_actual_vs_predicted,
            plot_model_comparison_chart, plot_scatter_actual_vs_predicted
        )

        metrics_df = evaluate_all_models(model_results)
        plot_actual_vs_predicted(model_results)
        plot_model_comparison_chart(metrics_df)
        plot_scatter_actual_vs_predicted(model_results)

        print("\n--- Model Performance Summary ---")
        print(metrics_df.to_string(index=False))

    # ============================================================
    # STEP 6: Feature Importance Analysis
    # ============================================================
    if 'importance' in steps and model_results is not None:
        print("\n" + "=" * 60)
        print("STEP 6/6: FEATURE IMPORTANCE")
        print("=" * 60)
        from src.feature_importance import plot_feature_importance_comparison
        importances = plot_feature_importance_comparison(model_results)

    # ============================================================
    # Pipeline Summary
    # ============================================================
    elapsed = time.time() - start_time

    print("\n" + "╔" + "═" * 58 + "╗")
    print("║  PIPELINE COMPLETE                                      ║")
    print("╚" + "═" * 58 + "╝")
    print(f"\n  Total time: {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
    print(f"  Output directory: {OUTPUT_DIR}")
    print(f"\n  Generated files:")

    for f in sorted(os.listdir(OUTPUT_DIR)):
        path = os.path.join(OUTPUT_DIR, f)
        size = os.path.getsize(path)
        print(f"    📊 {f} ({size/1024:.1f} KB)")

    print(f"\n  Data files:")
    for f in sorted(os.listdir(DATA_DIR)):
        path = os.path.join(DATA_DIR, f)
        size = os.path.getsize(path)
        print(f"    📄 {f} ({size/1024:.1f} KB)")

    print(f"\n  To launch the apps:")
    print(f"    cd {PROJECT_ROOT}")
    print(f"    streamlit run dashboard.py")
    print(f"    streamlit run analysis_workbench.py")

    return model_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="London Market workbook pipeline")
    parser.add_argument(
        '--steps', nargs='+',
        choices=['collect', 'preprocess', 'eda', 'train', 'evaluate', 'importance'],
        default=None,
        help="Specific pipeline steps to run. Default: all steps."
    )
    args = parser.parse_args()
    run_pipeline(steps=args.steps)
