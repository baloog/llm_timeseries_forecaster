"""
Improved Prompt Methods Benchmark Script.

This script evaluates the improved prompt-based methods on synthetic time series data.
It compares the performance of three enhanced approaches for both forecasting and classification.

The script loads synthetic data, runs all methods, computes metrics, and generates
comprehensive visualizations and reports.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for headless operation
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error, accuracy_score, confusion_matrix
)
from typing import Dict, List, Tuple, Any
import logging
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from preprocessing.synthetic_data import load_data
from preprocessing.windowing import create_sliding_windows, train_test_split_windows
from methods_improved.improved_prompt_methods import ImprovedPromptMethods


def setup_logging(log_path: Path) -> logging.Logger:
    """Set up logging to both file and console."""
    logger = logging.getLogger('improved_prompt_benchmark')
    logger.setLevel(logging.INFO)

    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # File handler
    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(logging.INFO)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def load_and_prepare_data(data_dir: Path, sequence_length: int = 50) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load and prepare synthetic data for evaluation.

    Args:
        data_dir: Directory containing processed data files
        sequence_length: Length of sequences for forecasting windows

    Returns:
        Tuple of (X_forecast_train, X_forecast_test, y_forecast_train, y_forecast_test,
                 X_class_train, X_class_test, y_class_train, y_class_test)
    """
    logger = logging.getLogger('improved_prompt_benchmark')

    # Load forecasting data and create windows
    logger.info("Loading forecasting data...")
    forecast_data_path = data_dir / 'forecasting_data.npy'
    if not forecast_data_path.exists():
        raise FileNotFoundError(f"Forecasting data not found: {forecast_data_path}")

    raw_forecast_data = np.load(forecast_data_path)
    X_forecast, y_forecast = create_sliding_windows(raw_forecast_data, sequence_length, output_length=1)

    # Load classification data
    logger.info("Loading classification data...")
    X_class, y_class = load_data('classification', data_dir)

    # Handle 3D classification data
    if X_class.ndim == 3 and X_class.shape[-1] == 1:
        X_class = X_class.squeeze(axis=-1)
        logger.info("Squeezed classification data to 2D")

    # Split both datasets chronologically
    logger.info("Splitting forecasting data...")
    X_forecast_train, X_forecast_test, y_forecast_train, y_forecast_test = train_test_split_windows(
        X_forecast, y_forecast, train_ratio=0.8
    )

    logger.info("Splitting classification data...")
    X_class_train, X_class_test, y_class_train, y_class_test = train_test_split_windows(
        X_class, y_class, train_ratio=0.8
    )

    logger.info(f"Data prepared - Forecast: {X_forecast_train.shape[0]} train, {X_forecast_test.shape[0]} test samples")
    logger.info(f"Classification: {X_class_train.shape[0]} train, {X_class_test.shape[0]} test samples")

    return (X_forecast_train, X_forecast_test, y_forecast_train, y_forecast_test,
            X_class_train, X_class_test, y_class_train, y_class_test)


def evaluate_forecasting_methods(X_test: np.ndarray, y_test: np.ndarray) -> Tuple[Dict[str, float], pd.DataFrame]:
    """
    Evaluate all improved forecasting methods.

    Args:
        X_test: Test input sequences
        y_test: Test target values

    Returns:
        Tuple of (metrics_dict, predictions_df)
    """
    logger = logging.getLogger('improved_prompt_benchmark')
    logger.info("Evaluating forecasting methods...")

    methods = ['improved_zero_shot', 'improved_few_shot', 'improved_chain_of_thought']
    results = {}
    predictions_data = []

    for method_name in methods:
        logger.info(f"Running {method_name} forecasting...")

        predictions = []
        for i, series in enumerate(X_test):
            if method_name == 'improved_zero_shot':
                pred = ImprovedPromptMethods.improved_zero_shot_forecast(series)
            elif method_name == 'improved_few_shot':
                pred = ImprovedPromptMethods.improved_few_shot_forecast(series)
            elif method_name == 'improved_chain_of_thought':
                pred = ImprovedPromptMethods.improved_chain_of_thought_forecast(series)

            predictions.append(pred)

            # Store for detailed analysis
            predictions_data.append({
                'method': method_name,
                'sample_index': i,
                'true_value': y_test[i][0] if y_test.ndim > 1 else y_test[i],
                'predicted_value': pred,
                'error': abs(pred - (y_test[i][0] if y_test.ndim > 1 else y_test[i]))
            })

        predictions = np.array(predictions)
        true_values = y_test.flatten() if y_test.ndim > 1 else y_test

        # Compute MAE
        mae = mean_absolute_error(true_values, predictions)
        results[method_name] = mae

        logger.info(".4f")

    predictions_df = pd.DataFrame(predictions_data)
    return results, predictions_df


def evaluate_classification_methods(X_test: np.ndarray, y_test: np.ndarray) -> Tuple[Dict[str, float], pd.DataFrame]:
    """
    Evaluate all improved classification methods.

    Args:
        X_test: Test input sequences
        y_test: Test target labels

    Returns:
        Tuple of (metrics_dict, predictions_df)
    """
    logger = logging.getLogger('improved_prompt_benchmark')
    logger.info("Evaluating classification methods...")

    methods = ['improved_zero_shot', 'improved_few_shot', 'improved_chain_of_thought']
    results = {}
    predictions_data = []

    for method_name in methods:
        logger.info(f"Running {method_name} classification...")

        predictions = []
        for i, series in enumerate(X_test):
            if method_name == 'improved_zero_shot':
                pred = ImprovedPromptMethods.improved_zero_shot_classification(series)
            elif method_name == 'improved_few_shot':
                pred = ImprovedPromptMethods.improved_few_shot_classification(series)
            elif method_name == 'improved_chain_of_thought':
                pred = ImprovedPromptMethods.improved_chain_of_thought_classification(series)

            predictions.append(pred)

            # Store for detailed analysis
            predictions_data.append({
                'method': method_name,
                'sample_index': i,
                'true_label': int(y_test[i]),
                'predicted_label': int(pred),
                'correct': int(y_test[i]) == int(pred)
            })

        predictions = np.array(predictions)

        # Compute accuracy
        accuracy = accuracy_score(y_test, predictions)
        results[method_name] = accuracy

        # Check class distribution to ensure no collapse
        unique_preds, counts = np.unique(predictions, return_counts=True)
        logger.info(f"{method_name} - Accuracy: {accuracy:.4f}, Predicted classes: {dict(zip(unique_preds, counts))}")

    predictions_df = pd.DataFrame(predictions_data)
    return results, predictions_df


def create_forecasting_plots(results: Dict[str, float], predictions_df: pd.DataFrame, plots_dir: Path) -> None:
    """Create forecasting evaluation plots."""
    logger = logging.getLogger('improved_prompt_benchmark')

    # MAE comparison bar chart
    methods = list(results.keys())
    mae_values = list(results.values())

    plt.figure(figsize=(10, 6))
    bars = plt.bar(methods, mae_values, color=['skyblue', 'lightgreen', 'salmon'])
    plt.title('Improved Forecasting Methods - MAE Comparison')
    plt.ylabel('Mean Absolute Error')
    plt.xticks(rotation=45)

    # Add value labels on bars
    for bar, value in zip(bars, mae_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                '.4f', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(plots_dir / 'improved_forecasting_mae_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved forecasting MAE comparison plot")

    # Error distribution plots
    for method in methods:
        method_data = predictions_df[predictions_df['method'] == method]
        errors = method_data['error'].values

        plt.figure(figsize=(8, 6))
        plt.hist(errors, bins=30, alpha=0.7, color='orange', edgecolor='black')
        plt.xlabel('Prediction Error')
        plt.ylabel('Frequency')
        plt.title(f'Error Distribution - {method.replace("_", " ").title()}')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plots_dir / f'improved_forecasting_error_distribution_{method}.png',
                   dpi=300, bbox_inches='tight')
        plt.close()

    logger.info("Saved forecasting error distribution plots")


def create_classification_plots(results: Dict[str, float], predictions_df: pd.DataFrame, plots_dir: Path) -> None:
    """Create classification evaluation plots."""
    logger = logging.getLogger('improved_prompt_benchmark')

    # Accuracy comparison bar chart
    methods = list(results.keys())
    acc_values = list(results.values())

    plt.figure(figsize=(10, 6))
    bars = plt.bar(methods, acc_values, color=['skyblue', 'lightgreen', 'salmon'])
    plt.title('Improved Classification Methods - Accuracy Comparison')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    plt.xticks(rotation=45)

    # Add value labels on bars
    for bar, value in zip(bars, acc_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                '.4f', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(plots_dir / 'improved_classification_accuracy_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved classification accuracy comparison plot")

    # Confusion matrices
    for method in methods:
        method_data = predictions_df[predictions_df['method'] == method]
        true_labels = method_data['true_label'].values
        pred_labels = method_data['predicted_label'].values

        cm = confusion_matrix(true_labels, pred_labels)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Class 0', 'Class 1', 'Class 2'],
                   yticklabels=['Class 0', 'Class 1', 'Class 2'])
        plt.title(f'Confusion Matrix - {method.replace("_", " ").title()}')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig(plots_dir / f'improved_classification_confusion_matrix_{method}.png',
                   dpi=300, bbox_inches='tight')
        plt.close()

    logger.info("Saved classification confusion matrix plots")


def save_results(results_forecast: Dict[str, float], results_class: Dict[str, float],
                predictions_forecast: pd.DataFrame, predictions_class: pd.DataFrame,
                output_dir: Path) -> None:
    """Save all results to CSV files."""
    logger = logging.getLogger('improved_prompt_benchmark')

    tables_dir = output_dir / 'tables'
    predictions_dir = output_dir / 'predictions'

    # Save forecasting results
    forecast_results_df = pd.DataFrame([results_forecast])
    forecast_results_df.to_csv(tables_dir / 'improved_forecasting_results.csv', index=False)

    # Save classification results
    class_results_df = pd.DataFrame([results_class])
    class_results_df.to_csv(tables_dir / 'improved_classification_results.csv', index=False)

    # Save predictions
    predictions_forecast.to_csv(predictions_dir / 'improved_forecasting_predictions.csv', index=False)
    predictions_class.to_csv(predictions_dir / 'improved_classification_predictions.csv', index=False)

    logger.info("Saved all results and predictions to CSV files")


def create_output_directories(output_dir: Path) -> None:
    """Create all necessary output directories."""
    subdirs = ['tables', 'plots', 'predictions', 'logs']
    for subdir in subdirs:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)


def main():
    """Main function to run the improved prompt methods benchmark."""
    # Set up paths
    project_root = Path(__file__).parent.parent.parent
    data_dir = project_root / 'data' / 'processed'
    output_dir = project_root / 'outputs' / 'improved_prompt_methods'

    # Create output directories
    create_output_directories(output_dir)

    # Set up logging
    log_path = output_dir / 'logs' / 'improved_prompt_benchmark.log'
    logger = setup_logging(log_path)

    logger.info("Starting Improved Prompt Methods Benchmark")
    logger.info(f"Output directory: {output_dir}")

    try:
        # Load and prepare data
        (X_forecast_train, X_forecast_test, y_forecast_train, y_forecast_test,
         X_class_train, X_class_test, y_class_train, y_class_test) = load_and_prepare_data(data_dir)

        # Evaluate forecasting methods
        forecast_results, forecast_predictions = evaluate_forecasting_methods(X_forecast_test, y_forecast_test)

        # Evaluate classification methods
        class_results, class_predictions = evaluate_classification_methods(X_class_test, y_class_test)

        # Save results
        logger.info("Saving results...")
        save_results(forecast_results, class_results, forecast_predictions, class_predictions, output_dir)

        # Create plots
        logger.info("Creating plots...")
        create_forecasting_plots(forecast_results, forecast_predictions, output_dir / 'plots')
        create_classification_plots(class_results, class_predictions, output_dir / 'plots')

        logger.info("Improved prompt methods benchmark completed successfully!")
        logger.info(f"All outputs saved to: {output_dir}")

        # Print summary
        logger.info("=== SUMMARY ===")
        logger.info("Forecasting Results (MAE):")
        for method, mae in forecast_results.items():
            logger.info(".4f")

        logger.info("Classification Results (Accuracy):")
        for method, acc in class_results.items():
            logger.info(".4f")

    except Exception as e:
        logger.error(f"Error during benchmark: {e}")
        raise


if __name__ == "__main__":
    main()