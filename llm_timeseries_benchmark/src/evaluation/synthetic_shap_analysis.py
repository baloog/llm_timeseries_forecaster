"""
SHAP Explainability Analysis for Synthetic Classification Dataset.

This module performs SHAP (SHapley Additive exPlanations) analysis on a RandomForest
classifier trained on synthetic time series classification data. It provides
feature importance explanations and visualizations to understand model decisions.

The analysis uses the processed synthetic classification data and generates:
- Model performance metrics
- SHAP summary plots (bar and dot)
- Top features CSV
- Model metrics CSV

Usage:
    python src/evaluation/synthetic_shap_analysis.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for headless operation
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import shap
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from preprocessing.windowing import train_test_split_windows


def load_synthetic_classification_data(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Load synthetic classification data from processed files.

    Args:
        data_dir: Directory containing the processed data files.

    Returns:
        Tuple of (X, y) where X is features and y is labels.
    """
    print("Loading synthetic classification data...")

    X_path = data_dir / 'classification_data.npy'
    y_path = data_dir / 'classification_labels.npy'

    if not X_path.exists() or not y_path.exists():
        raise FileNotFoundError(f"Data files not found in {data_dir}")

    X = np.load(X_path)
    y = np.load(y_path)

    print(f"Loaded X shape: {X.shape}, y shape: {y.shape}")

    # Squeeze if 3D with last dimension 1
    if X.ndim == 3 and X.shape[-1] == 1:
        print("Squeezing X from 3D to 2D...")
        X = X.squeeze(axis=-1)
        print(f"New X shape: {X.shape}")

    return X, y


def create_feature_names(sequence_length: int) -> list[str]:
    """
    Create readable feature names for time series features.

    Args:
        sequence_length: Length of the time series sequence.

    Returns:
        List of feature names from t-49 to t-0.
    """
    print(f"Creating feature names for sequence length {sequence_length}...")
    feature_names = [f"timestep_t-{sequence_length - 1 - i}" for i in range(sequence_length)]
    return feature_names


def train_and_evaluate_model(X_train: np.ndarray,
                           y_train: np.ndarray,
                           X_test: np.ndarray,
                           y_test: np.ndarray) -> tuple[RandomForestClassifier, dict]:
    """
    Train RandomForest classifier and evaluate performance.

    Args:
        X_train: Training features.
        y_train: Training labels.
        X_test: Test features.
        y_test: Test labels.

    Returns:
        Tuple of (trained_model, metrics_dict).
    """
    print("Training RandomForest classifier...")

    # Initialize model with reasonable defaults
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1  # Use all available cores
    )

    # Train the model
    model.fit(X_train, y_train)

    print("Evaluating model performance...")

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted'),
        'recall': recall_score(y_test, y_pred, average='weighted'),
        'f1_score': f1_score(y_test, y_pred, average='weighted')
    }

    print(".4f")
    print(".4f")
    print(".4f")
    print(".4f")

    return model, metrics


def perform_shap_analysis(model: RandomForestClassifier,
                         X_train: np.ndarray,
                         X_test: np.ndarray,
                         feature_names: list[str],
                         output_dir: Path) -> None:
    """
    Perform SHAP analysis and generate visualizations.

    Args:
        model: Trained RandomForest model.
        X_train: Training features for explainer.
        X_test: Test features for analysis.
        feature_names: List of feature names.
        output_dir: Directory to save outputs.
    """
    print("Performing SHAP analysis...")

    # Create SHAP explainer
    explainer = shap.TreeExplainer(model)

    # Calculate SHAP values for test set
    # Use a subset for efficiency (first 100 samples)
    n_samples = min(100, len(X_test))
    X_test_sample = X_test[:n_samples]

    print(f"Calculating SHAP values for {n_samples} test samples...")
    shap_values = explainer.shap_values(X_test_sample)

    print("Generating SHAP plots...")

    # SHAP summary plot (bar)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test_sample,
                     feature_names=feature_names,
                     plot_type="bar",
                     show=False)
    plt.title("SHAP Feature Importance (Bar Plot)")
    plt.tight_layout()
    plt.savefig(output_dir / 'shap_summary_bar.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved shap_summary_bar.png")

    # SHAP summary plot (dot)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test_sample,
                     feature_names=feature_names,
                     show=False)
    plt.title("SHAP Feature Importance (Dot Plot)")
    plt.tight_layout()
    plt.savefig(output_dir / 'shap_summary_dot.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved shap_summary_dot.png")

    # Extract top features
    if isinstance(shap_values, list):
        # Multi-class case
        shap_values_combined = np.abs(shap_values[0])
        for i in range(1, len(shap_values)):
            shap_values_combined += np.abs(shap_values[i])
        shap_values_combined /= len(shap_values)
    else:
        # Binary case or multi-class as 3D array
        shap_values_combined = np.abs(shap_values)

    # Calculate mean absolute SHAP values across all features and samples
    if shap_values_combined.ndim == 3:
        # Multi-class: (n_samples, n_features, n_classes)
        feature_importance = np.mean(shap_values_combined, axis=(0, 2))
    else:
        # Binary: (n_samples, n_features)
        feature_importance = np.mean(shap_values_combined, axis=0)

    feature_importance = np.asarray(feature_importance).flatten()  # Ensure 1D

    top_features_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)

    top_features_df.to_csv(output_dir / 'shap_top_features.csv', index=False)
    print("Saved shap_top_features.csv")


def save_model_metrics(metrics: dict, output_dir: Path) -> None:
    """
    Save model performance metrics to CSV.

    Args:
        metrics: Dictionary of performance metrics.
        output_dir: Directory to save the file.
    """
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(output_dir / 'shap_model_metrics.csv', index=False)
    print("Saved shap_model_metrics.csv")


def main():
    """Main function to run the SHAP analysis."""
    print("Starting SHAP analysis for synthetic classification dataset...")

    # Set up paths
    project_root = Path(__file__).parent.parent.parent
    data_dir = project_root / 'data' / 'processed'
    output_dir = project_root / 'outputs' / 'shap' / 'synthetic'

    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Load data
        X, y = load_synthetic_classification_data(data_dir)

        # Create feature names
        sequence_length = X.shape[1]
        feature_names = create_feature_names(sequence_length)

        # Split data (chronological split as per project style)
        print("Splitting data into train/test sets...")
        X_train, X_test, y_train, y_test = train_test_split_windows(X, y, train_ratio=0.8)
        print(f"Train set: {X_train.shape[0]} samples, Test set: {X_test.shape[0]} samples")

        # Train and evaluate model
        model, metrics = train_and_evaluate_model(X_train, y_train, X_test, y_test)

        # Save model metrics
        save_model_metrics(metrics, output_dir)

        # Perform SHAP analysis
        perform_shap_analysis(model, X_train, X_test, feature_names, output_dir)

        print("SHAP analysis completed successfully!")
        print(f"Outputs saved to: {output_dir}")

    except Exception as e:
        print(f"Error during SHAP analysis: {e}")
        raise


if __name__ == "__main__":
    main()