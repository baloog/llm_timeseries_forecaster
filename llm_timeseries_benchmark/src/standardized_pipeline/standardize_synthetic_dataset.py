"""
Standardized Synthetic Dataset Pipeline.

This script loads raw synthetic time series data and creates a standardized
pipeline with proper train/validation/test splits, normalization, and metadata.

Key Features:
- Chronological splits (no shuffling) to preserve time series integrity
- Fit scalers on training data only to prevent data leakage
- Handle 2D to 3D shape conversion automatically
- Comprehensive logging and metadata tracking
- Validation tables and visualization plots

Usage:
    python src/standardized_pipeline/standardize_synthetic_dataset.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import joblib
import logging
import sys
from typing import Tuple, Dict, List, Optional


def setup_logging(log_path: Path) -> logging.Logger:
    """Set up logging to both file and console."""
    logger = logging.getLogger('standardize_synthetic_dataset')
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


def check_file_exists(file_path: Path, logger: logging.Logger) -> bool:
    """
    Check if a file exists and log appropriate message.
    
    Args:
        file_path: Path to check
        logger: Logger instance
    
    Returns:
        True if file exists, False otherwise
    """
    if file_path.exists():
        logger.info(f"Found: {file_path}")
        return True
    else:
        logger.error(f"MISSING: {file_path}")
        return False


def load_synthetic_data(data_dir: Path, logger: logging.Logger) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load synthetic forecasting and classification data.
    
    Args:
        data_dir: Directory containing processed data
        logger: Logger instance
    
    Returns:
        Tuple of (X_forecast, y_forecast, X_class, y_class)
    
    Raises:
        FileNotFoundError: If required data files are missing
    """
    logger.info("=" * 70)
    logger.info("LOADING SYNTHETIC DATA")
    logger.info("=" * 70)

    # Check required files
    forecast_X_path = data_dir / 'forecasting_data.npy'
    forecast_y_path = data_dir / 'forecasting_data.npy'  # Will use create_sliding_windows to get targets
    class_X_path = data_dir / 'classification_data.npy'
    class_y_path = data_dir / 'classification_labels.npy'

    all_exist = all([
        check_file_exists(forecast_X_path, logger),
        check_file_exists(class_X_path, logger),
        check_file_exists(class_y_path, logger)
    ])

    if not all_exist:
        raise FileNotFoundError(
            "\nMissing required synthetic data files!\n"
            "Please run the data generation script first:\n"
            "    python src/preprocessing/synthetic_data.py\n"
            "Or call generate_and_save_demo_data() from the module."
        )

    # Load forecasting data
    logger.info("\nLoading forecasting data...")
    X_forecast = np.load(forecast_X_path)
    logger.info(f"Loaded X_forecast shape: {X_forecast.shape}")

    # Create sliding windows for forecasting targets
    from preprocessing.windowing import create_sliding_windows
    X_forecast_windows, y_forecast = create_sliding_windows(X_forecast, input_length=50, output_length=1)
    logger.info(f"Created windows - X shape: {X_forecast_windows.shape}, y shape: {y_forecast.shape}")

    # Load classification data
    logger.info("\nLoading classification data...")
    X_class = np.load(class_X_path)
    y_class = np.load(class_y_path)
    logger.info(f"Loaded X_class shape: {X_class.shape}")
    logger.info(f"Loaded y_class shape: {y_class.shape}")
    logger.info(f"Class distribution: {np.bincount(y_class)}")

    return X_forecast_windows, y_forecast, X_class, y_class


def handle_shape_conversion(X: np.ndarray, task_name: str, logger: logging.Logger) -> np.ndarray:
    """
    Handle shape conversion for input data.
    
    Converts 2D arrays to 3D by adding channel dimension.
    Logs and preserves other valid shapes.
    
    Args:
        X: Input array
        task_name: Name of task (for logging)
        logger: Logger instance
    
    Returns:
        Converted array (3D)
    """
    original_shape = X.shape
    logger.info(f"[{task_name}] Original shape: {original_shape}")

    if X.ndim == 2:
        # Convert 2D (samples, features) to 3D (samples, features, 1)
        X = X[:, :, np.newaxis]
        logger.info(f"[{task_name}] Converted 2D to 3D: {original_shape} -> {X.shape}")
    elif X.ndim == 3:
        logger.info(f"[{task_name}] Already 3D, keeping shape: {X.shape}")
    else:
        logger.warning(f"[{task_name}] Unexpected dimensionality: {X.ndim}. Attempting reshape...")
        X = X.reshape(X.shape[0], -1, 1)
        logger.info(f"[{task_name}] Reshaped to: {X.shape}")

    return X


def chronological_split(X: np.ndarray, y: np.ndarray, 
                       train_ratio: float = 0.70, 
                       val_ratio: float = 0.15,
                       logger: Optional[logging.Logger] = None) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Split data chronologically (no shuffling) into train/val/test.
    
    Args:
        X: Feature array
        y: Target array
        train_ratio: Proportion for training (default 0.70)
        val_ratio: Proportion for validation (default 0.15)
        logger: Optional logger instance
    
    Returns:
        Dictionary with splits: {
            'train': (X_train, y_train),
            'val': (X_val, y_val),
            'test': (X_test, y_test)
        }
    """
    n_samples = X.shape[0]
    train_idx = int(n_samples * train_ratio)
    val_idx = train_idx + int(n_samples * val_ratio)

    if logger:
        logger.info(f"Chronological split: train_idx={train_idx}, val_idx={val_idx}, total={n_samples}")

    return {
        'train': (X[:train_idx], y[:train_idx]),
        'val': (X[train_idx:val_idx], y[train_idx:val_idx]),
        'test': (X[val_idx:], y[val_idx:])
    }


def normalize_data(X_splits: Dict[str, Tuple[np.ndarray, np.ndarray]],
                  y_splits: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]] = None,
                  task_name: str = "task",
                  separate_target_scaler: bool = False,
                  logger: Optional[logging.Logger] = None) -> Tuple[Dict, Optional[Dict], Tuple]:
    """
    Normalize data using scaler fit only on training set.
    
    Args:
        X_splits: Dictionary with 'train', 'val', 'test' keys containing (X, y) tuples
        y_splits: Optional separate y splits for forecasting targets
        task_name: Name of task (for logging and scaler naming)
        separate_target_scaler: Whether to normalize y separately
        logger: Optional logger instance
    
    Returns:
        Tuple of (X_normalized_splits, y_normalized_splits, scalers_dict)
    """
    if logger:
        logger.info(f"\n[{task_name}] Normalizing data...")

    # Initialize scalers
    X_scaler = StandardScaler()
    y_scaler = None
    if separate_target_scaler:
        y_scaler = StandardScaler()

    # Extract training data to fit scaler
    X_train, _ = X_splits['train']
    
    # Reshape for scaler (flatten to 2D)
    n_samples, n_features, n_channels = X_train.shape
    X_train_flat = X_train.reshape(-1, n_features * n_channels)
    
    # Fit scaler on training data only
    X_scaler.fit(X_train_flat)
    if logger:
        logger.info(f"[{task_name}] Fit X_scaler on training set: {X_train_flat.shape}")

    # Normalize all splits
    X_normalized = {}
    for split_name, (X, y) in X_splits.items():
        X_flat = X.reshape(-1, n_features * n_channels)
        X_normalized_flat = X_scaler.transform(X_flat)
        X_normalized[split_name] = (X_normalized_flat.reshape(X.shape), y)
        if logger:
            logger.info(f"[{task_name}] Normalized {split_name}: {X.shape}")

    # Normalize targets if separate
    y_normalized = None
    y_scaler_out = None
    if separate_target_scaler and y_splits is not None:
        y_normalized = {}
        y_train = y_splits['train']
        y_train_reshaped = y_train.reshape(-1, 1)
        
        y_scaler = StandardScaler()
        y_scaler.fit(y_train_reshaped)
        if logger:
            logger.info(f"[{task_name}] Fit y_scaler on training targets: {y_train_reshaped.shape}")

        for split_name in y_splits.keys():
            y = y_splits[split_name]
            y_reshaped = y.reshape(-1, 1)
            y_normalized_flat = y_scaler.transform(y_reshaped)
            y_normalized[split_name] = y_normalized_flat.reshape(y.shape)
            if logger:
                logger.info(f"[{task_name}] Normalized y_{split_name}: {y.shape}")
        
        y_scaler_out = y_scaler

    scalers = {
        'X_scaler': X_scaler,
        'y_scaler': y_scaler_out
    }

    return X_normalized, y_normalized, scalers


def save_splits(splits: Dict[str, np.ndarray], output_dir: Path, prefix: str, logger: logging.Logger) -> None:
    """
    Save train/val/test splits to numpy files.
    
    Args:
        splits: Dictionary with 'train', 'val', 'test' keys
        output_dir: Output directory
        prefix: Prefix for filenames (e.g., 'forecasting_X', 'forecasting_y')
        logger: Logger instance
    """
    for split_name, data in splits.items():
        file_path = output_dir / f"{prefix}_{split_name}.npy"
        np.save(file_path, data)
        logger.info(f"Saved: {file_path} - shape {data.shape}")


def save_scalers(scalers: Dict, output_dir: Path, prefix: str, logger: logging.Logger) -> None:
    """
    Save scalers using joblib.
    
    Args:
        scalers: Dictionary with scalers
        output_dir: Output directory
        prefix: Prefix for filenames
        logger: Logger instance
    """
    for scaler_name, scaler in scalers.items():
        if scaler is not None:
            file_path = output_dir / f"{prefix}_{scaler_name}.pkl"
            joblib.dump(scaler, file_path)
            logger.info(f"Saved scaler: {file_path}")


def create_metadata_table(forecast_splits: Dict, class_splits: Dict, 
                         output_dir: Path, logger: logging.Logger) -> None:
    """
    Create and save dataset split summary table.
    
    Args:
        forecast_splits: Forecasting train/val/test splits
        class_splits: Classification train/val/test splits
        output_dir: Output directory
        logger: Logger instance
    """
    metadata_rows = []

    # Forecasting splits
    for split_name in ['train', 'val', 'test']:
        X, y = forecast_splits[split_name]
        metadata_rows.append({
            'task': 'forecasting',
            'split': split_name,
            'X_shape': str(X.shape),
            'y_shape': str(y.shape),
            'sample_count': X.shape[0],
            'sequence_length': X.shape[1],
            'feature_count': X.shape[2] if X.ndim > 2 else 1
        })

    # Classification splits
    for split_name in ['train', 'val', 'test']:
        X, y = class_splits[split_name]
        metadata_rows.append({
            'task': 'classification',
            'split': split_name,
            'X_shape': str(X.shape),
            'y_shape': str(y.shape),
            'sample_count': X.shape[0],
            'sequence_length': X.shape[1],
            'feature_count': X.shape[2] if X.ndim > 2 else 1
        })

    metadata_df = pd.DataFrame(metadata_rows)
    output_path = output_dir / 'dataset_split_summary.csv'
    metadata_df.to_csv(output_path, index=False)
    logger.info(f"\nSaved metadata: {output_path}")
    logger.info(f"\n{metadata_df.to_string(index=False)}")


def create_class_distribution_table(class_splits: Dict, output_dir: Path, logger: logging.Logger) -> None:
    """
    Create and save class distribution table.
    
    Args:
        class_splits: Classification train/val/test splits
        output_dir: Output directory
        logger: Logger instance
    """
    dist_rows = []

    for split_name in ['train', 'val', 'test']:
        _, y = class_splits[split_name]
        unique, counts = np.unique(y, return_counts=True)
        
        row = {'split': split_name}
        for class_id, count in zip(unique, counts):
            row[f'class_{int(class_id)}'] = int(count)
        dist_rows.append(row)

    # Ensure all classes are present
    all_classes = set()
    for row in dist_rows:
        all_classes.update([k for k in row.keys() if k.startswith('class_')])
    
    for row in dist_rows:
        for class_key in all_classes:
            if class_key not in row:
                row[class_key] = 0

    dist_df = pd.DataFrame(dist_rows)
    output_path = output_dir / 'class_distribution.csv'
    dist_df.to_csv(output_path, index=False)
    logger.info(f"Saved class distribution: {output_path}")
    logger.info(f"\n{dist_df.to_string(index=False)}")


def plot_distributions(forecast_splits: Dict, class_splits: Dict, output_dir: Path, logger: logging.Logger) -> None:
    """
    Create distribution plots for forecast targets and class labels.
    
    Args:
        forecast_splits: Forecasting splits
        class_splits: Classification splits
        output_dir: Output directory
        logger: Logger instance
    """
    logger.info("\nCreating distribution plots...")

    # Forecasting target distribution
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for idx, split_name in enumerate(['train', 'val', 'test']):
        _, y = forecast_splits[split_name]
        y_flat = y.flatten()
        axes[idx].hist(y_flat, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        axes[idx].set_title(f'Forecasting Target Distribution - {split_name.upper()}\n(n={len(y_flat)})')
        axes[idx].set_xlabel('Target Value')
        axes[idx].set_ylabel('Frequency')
        axes[idx].grid(True, alpha=0.3)

    plt.tight_layout()
    forecast_plot_path = output_dir / 'forecasting_target_distribution_train_val_test.png'
    plt.savefig(forecast_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved: {forecast_plot_path}")

    # Classification distribution
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for idx, split_name in enumerate(['train', 'val', 'test']):
        _, y = class_splits[split_name]
        unique, counts = np.unique(y, return_counts=True)
        axes[idx].bar(unique, counts, alpha=0.7, color='lightcoral', edgecolor='black')
        axes[idx].set_title(f'Classification Label Distribution - {split_name.upper()}\n(n={len(y)})')
        axes[idx].set_xlabel('Class Label')
        axes[idx].set_ylabel('Count')
        axes[idx].set_xticks(sorted(unique))
        axes[idx].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    class_plot_path = output_dir / 'classification_distribution_train_val_test.png'
    plt.savefig(class_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved: {class_plot_path}")


def main():
    """Main execution function."""
    # Set up paths
    project_root = Path(__file__).parent.parent.parent
    data_dir = project_root / 'data' / 'processed'
    output_dir = project_root / 'outputs' / 'standardized_synthetic_pipeline'
    log_dir = output_dir / 'logs'

    # Create log directory
    log_dir.mkdir(parents=True, exist_ok=True)

    # Set up logging
    log_path = log_dir / 'standardize_synthetic_dataset.log'
    logger = setup_logging(log_path)

    logger.info("\n" + "=" * 70)
    logger.info("STANDARDIZED SYNTHETIC DATASET PIPELINE")
    logger.info("=" * 70)
    logger.info(f"Project root: {project_root}")
    logger.info(f"Data directory: {data_dir}")
    logger.info(f"Output directory: {output_dir}")

    try:
        # Load data
        sys.path.insert(0, str(project_root / 'src'))
        X_forecast, y_forecast, X_class, y_class = load_synthetic_data(data_dir, logger)

        # Handle shape conversions
        logger.info("\n" + "=" * 70)
        logger.info("HANDLING SHAPE CONVERSIONS")
        logger.info("=" * 70)
        X_forecast = handle_shape_conversion(X_forecast, 'Forecasting', logger)
        X_class = handle_shape_conversion(X_class, 'Classification', logger)

        # Create chronological splits
        logger.info("\n" + "=" * 70)
        logger.info("CREATING CHRONOLOGICAL SPLITS")
        logger.info("=" * 70)

        forecast_splits_raw = chronological_split(X_forecast, y_forecast, logger=logger)
        logger.info("Forecasting splits created")

        class_splits_raw = chronological_split(X_class, y_class, logger=logger)
        logger.info("Classification splits created")

        # Normalize data
        logger.info("\n" + "=" * 70)
        logger.info("NORMALIZING DATA")
        logger.info("=" * 70)

        # Separate y_splits for forecasting targets
        forecast_y_splits = {
            'train': forecast_splits_raw['train'][1],
            'val': forecast_splits_raw['val'][1],
            'test': forecast_splits_raw['test'][1]
        }

        forecast_splits_norm, forecast_y_norm, forecast_scalers = normalize_data(
            forecast_splits_raw,
            y_splits=forecast_y_splits,
            task_name='Forecasting',
            separate_target_scaler=True,
            logger=logger
        )

        class_splits_norm, _, class_scalers = normalize_data(
            class_splits_raw,
            task_name='Classification',
            separate_target_scaler=False,
            logger=logger
        )

        # Save normalized splits
        logger.info("\n" + "=" * 70)
        logger.info("SAVING STANDARDIZED DATA")
        logger.info("=" * 70)

        data_output_dir = output_dir / 'data'
        data_output_dir.mkdir(parents=True, exist_ok=True)

        # Save forecasting splits
        logger.info("\nSaving forecasting splits...")
        for split_name in ['train', 'val', 'test']:
            X, _ = forecast_splits_norm[split_name]
            save_splits({split_name: X}, data_output_dir, 'forecasting_X', logger)

        # Save forecasting targets
        logger.info("\nSaving forecasting targets...")
        for split_name in ['train', 'val', 'test']:
            y = forecast_y_norm[split_name]
            save_splits({split_name: y}, data_output_dir, 'forecasting_y', logger)

        # Save classification splits
        logger.info("\nSaving classification splits...")
        for split_name in ['train', 'val', 'test']:
            X, y = class_splits_norm[split_name]
            save_splits({split_name: X}, data_output_dir, 'classification_X', logger)
            save_splits({split_name: y}, data_output_dir, 'classification_y', logger)

        # Save scalers
        logger.info("\n" + "=" * 70)
        logger.info("SAVING SCALERS")
        logger.info("=" * 70)
        save_scalers(forecast_scalers, data_output_dir, 'forecasting', logger)
        save_scalers(class_scalers, data_output_dir, 'classification', logger)

        # Create metadata and plots
        logger.info("\n" + "=" * 70)
        logger.info("CREATING METADATA AND PLOTS")
        logger.info("=" * 70)

        tables_dir = output_dir / 'tables'
        tables_dir.mkdir(parents=True, exist_ok=True)

        create_metadata_table(forecast_splits_norm, class_splits_norm, tables_dir, logger)
        create_class_distribution_table(class_splits_norm, tables_dir, logger)

        plots_dir = output_dir / 'plots'
        plots_dir.mkdir(parents=True, exist_ok=True)
        plot_distributions(forecast_splits_norm, class_splits_norm, plots_dir, logger)

        # Summary
        logger.info("\n" + "=" * 70)
        logger.info("STANDARDIZATION COMPLETE")
        logger.info("=" * 70)
        logger.info(f"All outputs saved to: {output_dir}")
        logger.info(f"Log file: {log_path}")

    except Exception as e:
        logger.error(f"ERROR: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
