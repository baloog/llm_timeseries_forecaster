"""
Synthetic Prompt Engineering Experiments.

This script compares three simulated prompt-engineering strategies on synthetic datasets:
- zero_shot: Basic prediction rules
- few_shot: Uses statistical patterns
- chain_of_thought: Incorporates reasoning about trends and patterns

The experiment is isolated and does not modify existing benchmark files.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for headless operation
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, mean_absolute_percentage_error,
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
from typing import Dict, List, Tuple, Any
import logging
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from preprocessing.synthetic_data import load_data
from preprocessing.windowing import create_sliding_windows, train_test_split_windows


def setup_logging(log_path: Path) -> logging.Logger:
    """Set up logging to both file and console."""
    logger = logging.getLogger('synthetic_prompt_experiments')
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


def load_forecasting_data(data_dir: Path, sequence_length: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load and prepare forecasting data by creating sliding windows.

    Args:
        data_dir: Directory containing the data files.
        sequence_length: Length of input sequences.

    Returns:
        Tuple of (X, y) where X is input sequences and y is targets.
    """
    logger = logging.getLogger('synthetic_prompt_experiments')

    # Load raw time series
    data_path = data_dir / 'forecasting_data.npy'
    if not data_path.exists():
        raise FileNotFoundError(
            f"Forecasting data file not found: {data_path}\n"
            "Please run the existing synthetic preprocessing/generation pipeline first."
        )

    raw_data = np.load(data_path)
    logger.info(f"Loaded raw forecasting data: shape {raw_data.shape}")

    # Create sliding windows for forecasting
    X, y = create_sliding_windows(raw_data, sequence_length, output_length=1)
    logger.info(f"Created forecasting windows: X shape {X.shape}, y shape {y.shape}")

    return X, y


def load_classification_data(data_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load classification data.

    Args:
        data_dir: Directory containing the data files.

    Returns:
        Tuple of (X, y) where X is sequences and y is labels.
    """
    logger = logging.getLogger('synthetic_prompt_experiments')

    # Load processed classification data
    X_path = data_dir / 'classification_data.npy'
    y_path = data_dir / 'classification_labels.npy'

    if not X_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"Classification data files not found: {X_path}, {y_path}\n"
            "Please run the existing synthetic preprocessing/generation pipeline first."
        )

    X = np.load(X_path)
    y = np.load(y_path)

    logger.info(f"Loaded classification data: X shape {X.shape}, y shape {y.shape}")

    # Squeeze if 3D with last dimension 1
    if X.ndim == 3 and X.shape[-1] == 1:
        X = X.squeeze(axis=-1)
        logger.info(f"Squeezed X to shape: {X.shape}")

    return X, y


def split_data_chronological(X: np.ndarray, y: np.ndarray, train_ratio: float = 0.8) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data chronologically (first 80% train, last 20% test).

    Args:
        X: Input features.
        y: Target values.
        train_ratio: Proportion for training.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    logger = logging.getLogger('synthetic_prompt_experiments')

    X_train, X_test, y_train, y_test = train_test_split_windows(X, y, train_ratio=train_ratio)

    logger.info(f"Data split - Train: {X_train.shape[0]} samples, Test: {X_test.shape[0]} samples")

    return X_train, X_test, y_train, y_test


# Forecasting Prompt Strategies

def forecasting_zero_shot(X: np.ndarray) -> np.ndarray:
    """
    Zero-shot forecasting: predict the last value in each sequence.

    Args:
        X: Input sequences of shape (n_samples, sequence_length).

    Returns:
        Predictions of shape (n_samples,).
    """
    return X[:, -1]  # Last value in each sequence


def forecasting_few_shot(X: np.ndarray) -> np.ndarray:
    """
    Few-shot forecasting: predict average of the last 5 values.

    Args:
        X: Input sequences of shape (n_samples, sequence_length).

    Returns:
        Predictions of shape (n_samples,).
    """
    return np.mean(X[:, -5:], axis=1)  # Average of last 5 values


def forecasting_chain_of_thought(X: np.ndarray) -> np.ndarray:
    """
    Chain-of-thought forecasting: predict last value plus average trend from last 10 differences.

    Args:
        X: Input sequences of shape (n_samples, sequence_length).

    Returns:
        Predictions of shape (n_samples,).
    """
    last_values = X[:, -1]  # Last value in each sequence

    # Calculate differences over the last 10 points
    recent_data = X[:, -10:]
    differences = np.diff(recent_data, axis=1)  # Shape: (n_samples, 9)
    avg_trend = np.mean(differences, axis=1)  # Average trend

    return last_values + avg_trend


# Classification Prompt Strategies

def classification_zero_shot(X: np.ndarray) -> np.ndarray:
    """
    Zero-shot classification: predict class based on sequence mean.

    Class 0: mean < 0
    Class 1: 0 <= mean < 1
    Class 2: mean >= 1

    Args:
        X: Input sequences of shape (n_samples, sequence_length).

    Returns:
        Predictions of shape (n_samples,).
    """
    means = np.mean(X, axis=1)
    predictions = np.zeros_like(means, dtype=int)
    predictions[means >= 1] = 2
    predictions[(means >= 0) & (means < 1)] = 1
    return predictions


def classification_few_shot(X: np.ndarray) -> np.ndarray:
    """
    Few-shot classification: use mean and standard deviation rules.

    Class 0: mean < 0 or std > 1.5
    Class 1: 0 <= mean < 1 and std <= 1.5
    Class 2: mean >= 1

    Args:
        X: Input sequences of shape (n_samples, sequence_length).

    Returns:
        Predictions of shape (n_samples,).
    """
    means = np.mean(X, axis=1)
    stds = np.std(X, axis=1)

    predictions = np.zeros_like(means, dtype=int)
    predictions[means >= 1] = 2
    predictions[(means >= 0) & (means < 1) & (stds <= 1.5)] = 1
    predictions[(means < 0) | (stds > 1.5)] = 0

    return predictions


def classification_chain_of_thought(X: np.ndarray) -> np.ndarray:
    """
    Chain-of-thought classification: use trend, variance, and sequence-shape reasoning.

    Analyzes:
    - Trend: slope over the sequence
    - Variance: spread of values
    - Shape: sinusoidal vs. pulse vs. sawtooth patterns

    Args:
        X: Input sequences of shape (n_samples, sequence_length).

    Returns:
        Predictions of shape (n_samples,).
    """
    n_samples, seq_len = X.shape
    predictions = np.zeros(n_samples, dtype=int)

    for i in range(n_samples):
        seq = X[i]

        # Trend: linear slope
        t = np.arange(seq_len)
        slope = np.polyfit(t, seq, 1)[0]

        # Variance
        variance = np.var(seq)

        # Shape analysis: check for sinusoidal patterns
        # Simple heuristic: check autocorrelation at different lags
        autocorr_10 = np.corrcoef(seq[:-10], seq[10:])[0, 1] if seq_len > 10 else 0
        autocorr_20 = np.corrcoef(seq[:-20], seq[20:])[0, 1] if seq_len > 20 else 0

        # Decision rules based on trend, variance, and autocorrelation
        if slope > 0.1 and variance < 0.5:
            predictions[i] = 2  # Sawtooth-like with upward trend
        elif autocorr_10 > 0.5 or autocorr_20 > 0.3:
            predictions[i] = 0  # Sinusoidal patterns
        elif variance > 1.0 and slope < 0.05:
            predictions[i] = 1  # Pulse-like with high variance
        else:
            predictions[i] = 1  # Default to pulse-like

    return predictions


def evaluate_forecasting(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Evaluate forecasting predictions.

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        Dictionary of metrics.
    """
    metrics = {
        'mae': mean_absolute_error(y_true, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
    }

    # MAPE only if no zero values in true
    if np.all(y_true != 0):
        metrics['mape'] = mean_absolute_percentage_error(y_true, y_pred)
    else:
        metrics['mape'] = np.nan

    return metrics


def evaluate_classification(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Evaluate classification predictions.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.

    Returns:
        Dictionary of metrics including confusion matrix.
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted'),
        'recall': recall_score(y_true, y_pred, average='weighted'),
        'f1_score': f1_score(y_true, y_pred, average='weighted'),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
    }

    return metrics


def run_forecasting_experiments(X_train: np.ndarray, X_test: np.ndarray,
                               y_train: np.ndarray, y_test: np.ndarray) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Run all forecasting prompt strategies and evaluate.

    Args:
        X_train: Training inputs.
        X_test: Test inputs.
        y_train: Training targets.
        y_test: Test targets.

    Returns:
        Tuple of (results_dict, predictions_df).
    """
    logger = logging.getLogger('synthetic_prompt_experiments')
    logger.info("Running forecasting experiments...")

    strategies = {
        'zero_shot': forecasting_zero_shot,
        'few_shot': forecasting_few_shot,
        'chain_of_thought': forecasting_chain_of_thought
    }

    results = {}
    predictions_data = []

    for name, strategy_func in strategies.items():
        logger.info(f"Running {name} forecasting strategy...")

        # Make predictions
        y_pred = strategy_func(X_test)

        # Evaluate
        metrics = evaluate_forecasting(y_test, y_pred)

        results[name] = {
            'metrics': metrics,
            'predictions': y_pred.tolist(),
            'true_values': y_test.tolist()
        }

        # Store for CSV
        for i, (true_val, pred_val) in enumerate(zip(y_test, y_pred)):
            predictions_data.append({
                'strategy': name,
                'sample_index': i,
                'true_value': true_val,
                'predicted_value': pred_val,
                'error': abs(true_val - pred_val)
            })

        logger.info(f"{name} - MAE: {metrics['mae']:.4f}, RMSE: {metrics['rmse']:.4f}")

    predictions_df = pd.DataFrame(predictions_data)
    return results, predictions_df


def run_classification_experiments(X_train: np.ndarray, X_test: np.ndarray,
                                  y_train: np.ndarray, y_test: np.ndarray) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Run all classification prompt strategies and evaluate.

    Args:
        X_train: Training inputs.
        X_test: Test inputs.
        y_train: Training labels.
        y_test: Test labels.

    Returns:
        Tuple of (results_dict, predictions_df).
    """
    logger = logging.getLogger('synthetic_prompt_experiments')
    logger.info("Running classification experiments...")

    strategies = {
        'zero_shot': classification_zero_shot,
        'few_shot': classification_few_shot,
        'chain_of_thought': classification_chain_of_thought
    }

    results = {}
    predictions_data = []

    for name, strategy_func in strategies.items():
        logger.info(f"Running {name} classification strategy...")

        # Make predictions
        y_pred = strategy_func(X_test)

        # Evaluate
        metrics = evaluate_classification(y_test, y_pred)

        results[name] = {
            'metrics': metrics,
            'predictions': y_pred.tolist(),
            'true_labels': y_test.tolist()
        }

        # Store for CSV
        for i, (true_label, pred_label) in enumerate(zip(y_test, y_pred)):
            predictions_data.append({
                'strategy': name,
                'sample_index': i,
                'true_label': true_label,
                'predicted_label': pred_label,
                'correct': true_label == pred_label
            })

        logger.info(f"{name} - Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1_score']:.4f}")

    predictions_df = pd.DataFrame(predictions_data)
    return results, predictions_df


def save_forecasting_results(results: Dict[str, Any], predictions_df: pd.DataFrame, output_dir: Path) -> None:
    """Save forecasting results and plots."""
    logger = logging.getLogger('synthetic_prompt_experiments')
    tables_dir = output_dir / 'tables'
    plots_dir = output_dir / 'plots'
    predictions_dir = output_dir / 'predictions'

    # Save results table
    results_data = []
    for strategy, data in results.items():
        metrics = data['metrics']
        results_data.append({
            'strategy': strategy,
            'mae': metrics['mae'],
            'rmse': metrics['rmse'],
            'mape': metrics['mape']
        })

    results_df = pd.DataFrame(results_data)
    results_df.to_csv(tables_dir / 'prompt_forecasting_results.csv', index=False)
    logger.info("Saved forecasting results table")

    # Save predictions
    predictions_df.to_csv(predictions_dir / 'prompt_forecasting_predictions.csv', index=False)
    logger.info("Saved forecasting predictions")

    # Create plots
    create_forecasting_plots(results, plots_dir)
    logger.info("Saved forecasting plots")


def save_classification_results(results: Dict[str, Any], predictions_df: pd.DataFrame, output_dir: Path) -> None:
    """Save classification results and plots."""
    logger = logging.getLogger('synthetic_prompt_experiments')
    tables_dir = output_dir / 'tables'
    plots_dir = output_dir / 'plots'
    predictions_dir = output_dir / 'predictions'

    # Save results table
    results_data = []
    for strategy, data in results.items():
        metrics = data['metrics']
        results_data.append({
            'strategy': strategy,
            'accuracy': metrics['accuracy'],
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1_score': metrics['f1_score']
        })

    results_df = pd.DataFrame(results_data)
    results_df.to_csv(tables_dir / 'prompt_classification_results.csv', index=False)
    logger.info("Saved classification results table")

    # Save predictions
    predictions_df.to_csv(predictions_dir / 'prompt_classification_predictions.csv', index=False)
    logger.info("Saved classification predictions")

    # Create plots
    create_classification_plots(results, plots_dir)
    logger.info("Saved classification plots")


def create_forecasting_plots(results: Dict[str, Any], plots_dir: Path) -> None:
    """Create forecasting visualization plots."""
    # MAE comparison
    strategies = list(results.keys())
    mae_values = [results[s]['metrics']['mae'] for s in strategies]

    plt.figure(figsize=(8, 6))
    plt.bar(strategies, mae_values, color=['skyblue', 'lightgreen', 'salmon'])
    plt.title('Forecasting MAE Comparison')
    plt.ylabel('Mean Absolute Error')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(plots_dir / 'prompt_forecasting_mae_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Actual vs Predicted plots
    for strategy in strategies:
        true_vals = np.array(results[strategy]['true_values'])
        pred_vals = np.array(results[strategy]['predictions'])

        plt.figure(figsize=(8, 6))
        plt.scatter(true_vals, pred_vals, alpha=0.6, color='blue')
        plt.plot([true_vals.min(), true_vals.max()], [true_vals.min(), true_vals.max()],
                'r--', linewidth=2, label='Perfect Prediction')
        plt.xlabel('True Values')
        plt.ylabel('Predicted Values')
        plt.title(f'Actual vs Predicted - {strategy.replace("_", " ").title()}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plots_dir / f'prompt_forecasting_actual_vs_predicted_{strategy}.png',
                   dpi=300, bbox_inches='tight')
        plt.close()

    # Error distribution plots
    for strategy in strategies:
        true_vals = np.array(results[strategy]['true_values'])
        pred_vals = np.array(results[strategy]['predictions'])
        errors = true_vals - pred_vals

        plt.figure(figsize=(8, 6))
        plt.hist(errors.flatten(), bins=30, alpha=0.7, color='orange', edgecolor='black')
        plt.xlabel('Prediction Error')
        plt.ylabel('Frequency')
        plt.title(f'Error Distribution - {strategy.replace("_", " ").title()}')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(plots_dir / f'prompt_forecasting_error_distribution_{strategy}.png',
                   dpi=300, bbox_inches='tight')
        plt.close()


def create_classification_plots(results: Dict[str, Any], plots_dir: Path) -> None:
    """Create classification visualization plots."""
    # Accuracy comparison
    strategies = list(results.keys())
    acc_values = [results[s]['metrics']['accuracy'] for s in strategies]

    plt.figure(figsize=(8, 6))
    plt.bar(strategies, acc_values, color=['skyblue', 'lightgreen', 'salmon'])
    plt.title('Classification Accuracy Comparison')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(plots_dir / 'prompt_classification_accuracy_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Confusion matrices
    for strategy in strategies:
        cm = np.array(results[strategy]['metrics']['confusion_matrix'])

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Class 0', 'Class 1', 'Class 2'],
                   yticklabels=['Class 0', 'Class 1', 'Class 2'])
        plt.title(f'Confusion Matrix - {strategy.replace("_", " ").title()}')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig(plots_dir / f'prompt_classification_confusion_matrix_{strategy}.png',
                   dpi=300, bbox_inches='tight')
        plt.close()

    # Class distribution plots
    for strategy in strategies:
        pred_labels = np.array(results[strategy]['predictions'])

        plt.figure(figsize=(8, 6))
        unique_labels, counts = np.unique(pred_labels, return_counts=True)
        plt.bar(unique_labels, counts, color=['skyblue', 'lightgreen', 'salmon'])
        plt.xlabel('Predicted Class')
        plt.ylabel('Count')
        plt.title(f'Class Distribution - {strategy.replace("_", " ").title()}')
        plt.xticks([0, 1, 2])
        plt.tight_layout()
        plt.savefig(plots_dir / f'prompt_classification_class_distribution_{strategy}.png',
                   dpi=300, bbox_inches='tight')
        plt.close()


def create_output_directories(output_dir: Path) -> None:
    """Create all necessary output directories."""
    subdirs = ['tables', 'plots', 'predictions', 'logs']
    for subdir in subdirs:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)


def create_readme(output_dir: Path) -> None:
    """Create README.md file explaining the experiment."""
    readme_content = f"""# Synthetic Prompt Engineering Experiments

This directory contains results from isolated prompt engineering experiments on synthetic datasets.

## Experiment Purpose

This experiment compares three simulated prompt-engineering strategies on synthetic time series data:
- **zero_shot**: Basic prediction rules without examples
- **few_shot**: Uses statistical patterns and simple heuristics
- **chain_of_thought**: Incorporates reasoning about trends, patterns, and temporal dynamics

## Prompt Strategies

### Forecasting Task
- **zero_shot**: Predict the last value in the sequence
- **few_shot**: Predict average of the last 5 values
- **chain_of_thought**: Predict last value plus average trend from the last 10 differences

### Classification Task
- **zero_shot**: Simple mean-based class prediction
- **few_shot**: Use mean and standard deviation rules
- **chain_of_thought**: Use trend, variance, and sequence-shape reasoning

## Data
- Uses only synthetic datasets from `data/processed/`
- Forecasting: Raw time series windowed into sequences of length 50
- Classification: Pre-processed windowed sequences of length 50
- Chronological split: First 80% for training, final 20% for testing

## Saved Outputs

### Tables (`tables/`)
- `prompt_forecasting_results.csv`: Forecasting metrics (MAE, RMSE, MAPE)
- `prompt_classification_results.csv`: Classification metrics (accuracy, precision, recall, F1)

### Predictions (`predictions/`)
- `prompt_forecasting_predictions.csv`: Detailed forecasting predictions and errors
- `prompt_classification_predictions.csv`: Detailed classification predictions and correctness

### Plots (`plots/`)
**Forecasting:**
- `prompt_forecasting_mae_comparison.png`: MAE comparison across strategies
- `prompt_forecasting_actual_vs_predicted_[strategy].png`: Scatter plots of true vs predicted
- `prompt_forecasting_error_distribution_[strategy].png`: Error distribution histograms

**Classification:**
- `prompt_classification_accuracy_comparison.png`: Accuracy comparison across strategies
- `prompt_classification_confusion_matrix_[strategy].png`: Confusion matrices
- `prompt_classification_class_distribution_[strategy].png`: Predicted class distributions

### Logs (`logs/`)
- `synthetic_prompt_experiments.log`: Detailed execution log

## Command to Run

```bash
python src/experiments/synthetic_prompt_experiments.py
```

## Notes

- This is an isolated experiment that does not modify existing benchmark files
- All plots use matplotlib Agg backend for headless operation
- Data shapes are safely handled (supports both 2D and 3D arrays)
- Missing data files will trigger clear error messages with instructions
"""

    with open(output_dir / 'README.md', 'w') as f:
        f.write(readme_content)


def main():
    """Main function to run the synthetic prompt experiments."""
    # Set up paths
    project_root = Path(__file__).parent.parent.parent
    data_dir = project_root / 'data' / 'processed'
    output_dir = project_root / 'outputs' / 'prompt_experiments_synthetic'

    # Create output directories
    create_output_directories(output_dir)

    # Set up logging
    log_path = output_dir / 'logs' / 'synthetic_prompt_experiments.log'
    logger = setup_logging(log_path)

    logger.info("Starting Synthetic Prompt Engineering Experiments")
    logger.info(f"Output directory: {output_dir}")

    try:
        # Load forecasting data
        logger.info("Loading forecasting data...")
        X_forecast, y_forecast = load_forecasting_data(data_dir, sequence_length=50)

        # Load classification data
        logger.info("Loading classification data...")
        X_class, y_class = load_classification_data(data_dir)

        # Split forecasting data
        logger.info("Splitting forecasting data...")
        X_forecast_train, X_forecast_test, y_forecast_train, y_forecast_test = split_data_chronological(
            X_forecast, y_forecast, train_ratio=0.8
        )

        # Split classification data
        logger.info("Splitting classification data...")
        X_class_train, X_class_test, y_class_train, y_class_test = split_data_chronological(
            X_class, y_class, train_ratio=0.8
        )

        # Run forecasting experiments
        forecast_results, forecast_predictions = run_forecasting_experiments(
            X_forecast_train, X_forecast_test, y_forecast_train, y_forecast_test
        )

        # Run classification experiments
        class_results, class_predictions = run_classification_experiments(
            X_class_train, X_class_test, y_class_train, y_class_test
        )

        # Save results
        logger.info("Saving forecasting results...")
        save_forecasting_results(forecast_results, forecast_predictions, output_dir)

        logger.info("Saving classification results...")
        save_classification_results(class_results, class_predictions, output_dir)

        # Create README
        logger.info("Creating README.md...")
        create_readme(output_dir)

        logger.info("Synthetic prompt engineering experiments completed successfully!")
        logger.info(f"All outputs saved to: {output_dir}")

    except Exception as e:
        logger.error(f"Error during experiments: {e}")
        raise


if __name__ == "__main__":
    main()