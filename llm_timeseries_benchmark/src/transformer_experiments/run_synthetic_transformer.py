"""
Synthetic Transformer Experiment Runner.

This script:
1. Loads standardized synthetic data
2. Creates PyTorch Transformer models
3. Trains and evaluates on forecasting task
4. Trains and evaluates on classification task
5. Saves checkpoints, metrics, predictions, and plots

Usage:
    python src/transformer_experiments/run_synthetic_transformer.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
import sys
import random
from typing import Tuple, Dict, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from transformer_experiments.synthetic_transformer_model import (
    TimeSeriesTransformerRegressor,
    TimeSeriesTransformerClassifier
)


# ============================================================================
# CONFIGURATION AND SETUP
# ============================================================================

def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def setup_logging(log_path: Path) -> logging.Logger:
    """Set up logging to file and console."""
    logger = logging.getLogger('synthetic_transformer')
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


def get_device() -> torch.device:
    """Get device (cuda if available, else cpu)."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return device


# ============================================================================
# DATA LOADING
# ============================================================================

def check_data_files(data_dir: Path, logger: logging.Logger) -> bool:
    """Check if all required standardized data files exist."""
    required_files = [
        # Forecasting
        'forecasting_X_train.npy',
        'forecasting_X_val.npy',
        'forecasting_X_test.npy',
        'forecasting_y_train.npy',
        'forecasting_y_val.npy',
        'forecasting_y_test.npy',
        # Classification
        'classification_X_train.npy',
        'classification_X_val.npy',
        'classification_X_test.npy',
        'classification_y_train.npy',
        'classification_y_val.npy',
        'classification_y_test.npy',
    ]
    
    all_exist = True
    for filename in required_files:
        filepath = data_dir / filename
        if filepath.exists():
            logger.info(f"Found: {filename}")
        else:
            logger.error(f"MISSING: {filename}")
            all_exist = False
    
    return all_exist


def load_standardized_data(data_dir: Path, logger: logging.Logger) -> Dict[str, np.ndarray]:
    """Load all standardized data files."""
    logger.info("=" * 70)
    logger.info("LOADING STANDARDIZED DATA")
    logger.info("=" * 70)
    
    if not check_data_files(data_dir, logger):
        raise FileNotFoundError(
            "\nMissing standardized data files!\n"
            "Please run: python src/standardized_pipeline/standardize_synthetic_dataset.py"
        )
    
    data = {}
    
    # Load forecasting data
    logger.info("\nLoading forecasting data...")
    data['forecast_X_train'] = np.load(data_dir / 'forecasting_X_train.npy')
    data['forecast_X_val'] = np.load(data_dir / 'forecasting_X_val.npy')
    data['forecast_X_test'] = np.load(data_dir / 'forecasting_X_test.npy')
    data['forecast_y_train'] = np.load(data_dir / 'forecasting_y_train.npy')
    data['forecast_y_val'] = np.load(data_dir / 'forecasting_y_val.npy')
    data['forecast_y_test'] = np.load(data_dir / 'forecasting_y_test.npy')
    
    logger.info(f"forecast_X_train: {data['forecast_X_train'].shape}")
    logger.info(f"forecast_X_val: {data['forecast_X_val'].shape}")
    logger.info(f"forecast_X_test: {data['forecast_X_test'].shape}")
    logger.info(f"forecast_y_train: {data['forecast_y_train'].shape}")
    
    # Load classification data
    logger.info("\nLoading classification data...")
    data['class_X_train'] = np.load(data_dir / 'classification_X_train.npy')
    data['class_X_val'] = np.load(data_dir / 'classification_X_val.npy')
    data['class_X_test'] = np.load(data_dir / 'classification_X_test.npy')
    data['class_y_train'] = np.load(data_dir / 'classification_y_train.npy')
    data['class_y_val'] = np.load(data_dir / 'classification_y_val.npy')
    data['class_y_test'] = np.load(data_dir / 'classification_y_test.npy')
    
    logger.info(f"class_X_train: {data['class_X_train'].shape}")
    logger.info(f"class_X_val: {data['class_X_val'].shape}")
    logger.info(f"class_X_test: {data['class_X_test'].shape}")
    logger.info(f"class_y_train: {data['class_y_train'].shape}")
    
    return data


# ============================================================================
# PYTORCH DATASETS
# ============================================================================

class ForecastingDataset(Dataset):
    """PyTorch Dataset for forecasting task."""
    
    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        Args:
            X: Feature array of shape (samples, seq_len, features)
            y: Target array of shape (samples, 1) or (samples,)
        """
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32).reshape(-1, 1))
    
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


class ClassificationDataset(Dataset):
    """PyTorch Dataset for classification task."""
    
    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        Args:
            X: Feature array of shape (samples, seq_len, features)
            y: Label array of shape (samples,)
        """
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))
    
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


# ============================================================================
# TRAINING AND EVALUATION
# ============================================================================

def train_epoch(model: nn.Module, train_loader: DataLoader, optimizer: optim.Optimizer,
                loss_fn: nn.Module, device: torch.device, logger: logging.Logger) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    
    for batch_X, batch_y in train_loader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)
        
        # Forward pass
        outputs = model(batch_X)
        loss = loss_fn(outputs, batch_y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(train_loader)
    return avg_loss


def validate(model: nn.Module, val_loader: DataLoader, loss_fn: nn.Module,
             device: torch.device, logger: logging.Logger) -> float:
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            outputs = model(batch_X)
            loss = loss_fn(outputs, batch_y)
            total_loss += loss.item()
    
    avg_loss = total_loss / len(val_loader)
    return avg_loss


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                device: torch.device, output_dir: Path, task_name: str,
                epochs: int = 30, learning_rate: float = 0.001,
                early_stopping_patience: int = 5,
                logger: logging.Logger = None) -> Tuple[nn.Module, Dict[str, List[float]]]:
    """
    Train a model with early stopping.
    
    Returns:
        Tuple of (best_model, history_dict)
    """
    logger.info(f"\n{'=' * 70}")
    logger.info(f"TRAINING {task_name} MODEL")
    logger.info(f"{'=' * 70}")
    
    # Loss and optimizer
    if task_name == "FORECASTING":
        loss_fn = nn.MSELoss()
    else:  # Classification
        loss_fn = nn.CrossEntropyLoss()
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': []
    }
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(epochs):
        # Training
        train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device, logger)
        
        # Validation
        val_loss = validate(model, val_loader, loss_fn, device, logger)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        logger.info(f"Epoch {epoch+1}/{epochs} - "
                   f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            # Save best model
            checkpoint_path = output_dir / 'checkpoints' / f'best_transformer_{task_name.lower().replace(" ", "_")}.pt'
            torch.save(model.state_dict(), checkpoint_path)
            logger.info(f"Best model saved: {checkpoint_path}")
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                logger.info(f"Early stopping triggered after {epoch+1} epochs (patience={early_stopping_patience})")
                break
    
    # Load best model
    checkpoint_path = output_dir / 'checkpoints' / f'best_transformer_{task_name.lower().replace(" ", "_")}.pt'
    model.load_state_dict(torch.load(checkpoint_path))
    
    return model, history


def evaluate_forecasting(model: nn.Module, test_loader: DataLoader,
                        device: torch.device, output_dir: Path,
                        logger: logging.Logger) -> Tuple[Dict, pd.DataFrame]:
    """Evaluate forecasting model on test set."""
    logger.info(f"\n{'=' * 70}")
    logger.info("EVALUATING FORECASTING MODEL")
    logger.info(f"{'=' * 70}")
    
    model.eval()
    all_actuals = []
    all_predictions = []
    
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            outputs = model(batch_X)
            
            all_actuals.extend(batch_y.cpu().numpy().flatten())
            all_predictions.extend(outputs.cpu().numpy().flatten())
    
    all_actuals = np.array(all_actuals)
    all_predictions = np.array(all_predictions)
    
    # Compute metrics
    mae = mean_absolute_error(all_actuals, all_predictions)
    rmse = np.sqrt(mean_squared_error(all_actuals, all_predictions))
    
    # MAPE with safe division
    mape = np.mean(np.abs((all_actuals - all_predictions) / (np.abs(all_actuals) + 1e-8))) * 100
    
    metrics = {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape
    }
    
    logger.info(f"MAE: {mae:.6f}")
    logger.info(f"RMSE: {rmse:.6f}")
    logger.info(f"MAPE: {mape:.2f}%")
    
    # Create predictions dataframe
    predictions_df = pd.DataFrame({
        'sample_index': np.arange(len(all_actuals)),
        'actual': all_actuals,
        'predicted': all_predictions,
        'absolute_error': np.abs(all_actuals - all_predictions)
    })
    
    return metrics, predictions_df


def evaluate_classification(model: nn.Module, test_loader: DataLoader,
                           device: torch.device, output_dir: Path,
                           logger: logging.Logger) -> Tuple[Dict, pd.DataFrame]:
    """Evaluate classification model on test set."""
    logger.info(f"\n{'=' * 70}")
    logger.info("EVALUATING CLASSIFICATION MODEL")
    logger.info(f"{'=' * 70}")
    
    model.eval()
    all_actuals = []
    all_predictions = []
    
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            outputs = model(batch_X)
            pred_classes = torch.argmax(outputs, dim=1)
            
            all_actuals.extend(batch_y.cpu().numpy())
            all_predictions.extend(pred_classes.cpu().numpy())
    
    all_actuals = np.array(all_actuals)
    all_predictions = np.array(all_predictions)
    
    # Compute metrics
    accuracy = accuracy_score(all_actuals, all_predictions)
    precision = precision_score(all_actuals, all_predictions, average='weighted', zero_division=0)
    recall = recall_score(all_actuals, all_predictions, average='weighted', zero_division=0)
    f1 = f1_score(all_actuals, all_predictions, average='weighted', zero_division=0)
    
    metrics = {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1
    }
    
    logger.info(f"Accuracy: {accuracy:.6f}")
    logger.info(f"Precision: {precision:.6f}")
    logger.info(f"Recall: {recall:.6f}")
    logger.info(f"F1-Score: {f1:.6f}")
    
    # Classification report
    logger.info("\nClassification Report:")
    report = classification_report(all_actuals, all_predictions, zero_division=0)
    logger.info(report)
    
    # Create predictions dataframe
    predictions_df = pd.DataFrame({
        'sample_index': np.arange(len(all_actuals)),
        'actual_class': all_actuals.astype(int),
        'predicted_class': all_predictions.astype(int),
        'correct': (all_actuals == all_predictions).astype(int)
    })
    
    return metrics, predictions_df, all_actuals, all_predictions


# ============================================================================
# PLOTTING
# ============================================================================

def plot_forecasting_results(predictions_df: pd.DataFrame, history: Dict,
                            output_dir: Path, logger: logging.Logger):
    """Create forecasting plots."""
    logger.info("\nCreating forecasting plots...")
    
    # Actual vs Predicted
    fig, ax = plt.subplots(figsize=(12, 5))
    sample_indices = predictions_df['sample_index'][:min(200, len(predictions_df))]
    ax.plot(sample_indices, predictions_df['actual'][:len(sample_indices)], 
            label='Actual', alpha=0.7, marker='o', markersize=3)
    ax.plot(sample_indices, predictions_df['predicted'][:len(sample_indices)], 
            label='Predicted', alpha=0.7, marker='s', markersize=3)
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Value')
    ax.set_title('Transformer Forecasting: Actual vs Predicted (First 200 Samples)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'plots' / 'transformer_forecasting_actual_vs_predicted.png',
               dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved: transformer_forecasting_actual_vs_predicted.png")
    
    # Error Distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(predictions_df['absolute_error'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    ax.set_xlabel('Absolute Error')
    ax.set_ylabel('Frequency')
    ax.set_title('Transformer Forecasting: Error Distribution')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(output_dir / 'plots' / 'transformer_forecasting_error_distribution.png',
               dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved: transformer_forecasting_error_distribution.png")
    
    # Loss Curve
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(history['train_loss'], label='Train Loss', marker='o')
    ax.plot(history['val_loss'], label='Validation Loss', marker='s')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Transformer Forecasting: Training History')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'plots' / 'transformer_forecasting_loss_curve.png',
               dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved: transformer_forecasting_loss_curve.png")


def plot_classification_results(predictions_df: pd.DataFrame, all_actuals: np.ndarray,
                               all_predictions: np.ndarray, history: Dict,
                               output_dir: Path, logger: logging.Logger):
    """Create classification plots."""
    logger.info("\nCreating classification plots...")
    
    # Confusion Matrix
    cm = confusion_matrix(all_actuals, all_predictions)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
               xticklabels=['Class 0', 'Class 1', 'Class 2'],
               yticklabels=['Class 0', 'Class 1', 'Class 2'],
               ax=ax)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    ax.set_title('Transformer Classification: Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_dir / 'plots' / 'transformer_classification_confusion_matrix.png',
               dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved: transformer_classification_confusion_matrix.png")
    
    # Class Distribution
    unique, counts = np.unique(all_actuals, return_counts=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    x_pos = np.arange(len(unique))
    ax.bar(x_pos - 0.2, counts, 0.4, label='Test Set', alpha=0.7, color='skyblue')
    
    # Predicted distribution
    unique_pred, counts_pred = np.unique(all_predictions, return_counts=True)
    # Align arrays
    counts_pred_aligned = np.zeros(len(unique))
    for i, u in enumerate(unique_pred):
        if u in unique:
            counts_pred_aligned[list(unique).index(u)] = counts_pred[i]
    
    ax.bar(x_pos + 0.2, counts_pred_aligned, 0.4, label='Predictions', alpha=0.7, color='lightcoral')
    ax.set_xlabel('Class Label')
    ax.set_ylabel('Count')
    ax.set_title('Transformer Classification: Class Distribution')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f'Class {u}' for u in unique])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(output_dir / 'plots' / 'transformer_classification_class_distribution.png',
               dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved: transformer_classification_class_distribution.png")
    
    # Loss Curve
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(history['train_loss'], label='Train Loss', marker='o')
    ax.plot(history['val_loss'], label='Validation Loss', marker='s')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Transformer Classification: Training History')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'plots' / 'transformer_classification_loss_curve.png',
               dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved: transformer_classification_loss_curve.png")


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Main execution function."""
    # Set seed for reproducibility
    set_seed(42)
    
    # Setup paths
    project_root = Path(__file__).parent.parent.parent
    data_dir = project_root / 'outputs' / 'standardized_synthetic_pipeline' / 'data'
    output_dir = project_root / 'outputs' / 'transformer_synthetic'
    
    # Create directories
    for subdir in ['checkpoints', 'tables', 'plots', 'predictions', 'logs']:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    log_path = output_dir / 'logs' / 'synthetic_transformer.log'
    logger = setup_logging(log_path)
    
    logger.info("=" * 70)
    logger.info("SYNTHETIC TRANSFORMER EXPERIMENT")
    logger.info("=" * 70)
    
    # Get device
    device = get_device()
    logger.info(f"Device: {device}")
    
    # Hyperparameters
    d_model = 64
    nhead = 4
    num_layers = 2
    dim_feedforward = 128
    dropout = 0.1
    batch_size = 32
    learning_rate = 0.001
    epochs = 30
    early_stopping_patience = 5
    
    logger.info(f"\nModel Hyperparameters:")
    logger.info(f"  d_model: {d_model}")
    logger.info(f"  nhead: {nhead}")
    logger.info(f"  num_layers: {num_layers}")
    logger.info(f"  dim_feedforward: {dim_feedforward}")
    logger.info(f"  dropout: {dropout}")
    logger.info(f"  batch_size: {batch_size}")
    logger.info(f"  learning_rate: {learning_rate}")
    logger.info(f"  epochs: {epochs}")
    logger.info(f"  early_stopping_patience: {early_stopping_patience}")
    
    try:
        # Load data
        data = load_standardized_data(data_dir, logger)
        
        # ====================================================================
        # FORECASTING
        # ====================================================================
        logger.info("\n" + "=" * 70)
        logger.info("FORECASTING TASK")
        logger.info("=" * 70)
        
        # Create datasets
        forecast_train_dataset = ForecastingDataset(data['forecast_X_train'], data['forecast_y_train'])
        forecast_val_dataset = ForecastingDataset(data['forecast_X_val'], data['forecast_y_val'])
        forecast_test_dataset = ForecastingDataset(data['forecast_X_test'], data['forecast_y_test'])
        
        # Create dataloaders
        forecast_train_loader = DataLoader(forecast_train_dataset, batch_size=batch_size, shuffle=True)
        forecast_val_loader = DataLoader(forecast_val_dataset, batch_size=batch_size, shuffle=False)
        forecast_test_loader = DataLoader(forecast_test_dataset, batch_size=batch_size, shuffle=False)
        
        logger.info(f"Train batches: {len(forecast_train_loader)}")
        logger.info(f"Val batches: {len(forecast_val_loader)}")
        logger.info(f"Test batches: {len(forecast_test_loader)}")
        
        # Create model
        input_dim = data['forecast_X_train'].shape[2]
        logger.info(f"Input dimension: {input_dim}")
        
        forecast_model = TimeSeriesTransformerRegressor(
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        ).to(device)
        
        logger.info(f"Model parameters: {sum(p.numel() for p in forecast_model.parameters())}")
        
        # Train
        forecast_model, forecast_history = train_model(
            forecast_model, forecast_train_loader, forecast_val_loader,
            device, output_dir, "FORECASTING",
            epochs=epochs, learning_rate=learning_rate,
            early_stopping_patience=early_stopping_patience,
            logger=logger
        )
        
        # Evaluate
        forecast_metrics, forecast_predictions = evaluate_forecasting(
            forecast_model, forecast_test_loader, device, output_dir, logger
        )
        
        # Plot
        plot_forecasting_results(forecast_predictions, forecast_history, output_dir, logger)
        
        # Save results
        forecast_metrics_df = pd.DataFrame([forecast_metrics])
        forecast_metrics_df.to_csv(output_dir / 'tables' / 'transformer_forecasting_results.csv', index=False)
        logger.info("Saved: transformer_forecasting_results.csv")
        
        forecast_predictions.to_csv(output_dir / 'predictions' / 'transformer_forecasting_predictions.csv', index=False)
        logger.info("Saved: transformer_forecasting_predictions.csv")
        
        # ====================================================================
        # CLASSIFICATION
        # ====================================================================
        logger.info("\n" + "=" * 70)
        logger.info("CLASSIFICATION TASK")
        logger.info("=" * 70)
        
        # Create datasets
        class_train_dataset = ClassificationDataset(data['class_X_train'], data['class_y_train'])
        class_val_dataset = ClassificationDataset(data['class_X_val'], data['class_y_val'])
        class_test_dataset = ClassificationDataset(data['class_X_test'], data['class_y_test'])
        
        # Create dataloaders
        class_train_loader = DataLoader(class_train_dataset, batch_size=batch_size, shuffle=True)
        class_val_loader = DataLoader(class_val_dataset, batch_size=batch_size, shuffle=False)
        class_test_loader = DataLoader(class_test_dataset, batch_size=batch_size, shuffle=False)
        
        logger.info(f"Train batches: {len(class_train_loader)}")
        logger.info(f"Val batches: {len(class_val_loader)}")
        logger.info(f"Test batches: {len(class_test_loader)}")
        
        # Create model
        input_dim = data['class_X_train'].shape[2]
        num_classes = int(np.max(data['class_y_train'])) + 1
        logger.info(f"Input dimension: {input_dim}")
        logger.info(f"Number of classes: {num_classes}")
        
        class_model = TimeSeriesTransformerClassifier(
            input_dim=input_dim,
            num_classes=num_classes,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        ).to(device)
        
        logger.info(f"Model parameters: {sum(p.numel() for p in class_model.parameters())}")
        
        # Train
        class_model, class_history = train_model(
            class_model, class_train_loader, class_val_loader,
            device, output_dir, "CLASSIFICATION",
            epochs=epochs, learning_rate=learning_rate,
            early_stopping_patience=early_stopping_patience,
            logger=logger
        )
        
        # Evaluate
        class_metrics, class_predictions, all_actuals, all_predictions = evaluate_classification(
            class_model, class_test_loader, device, output_dir, logger
        )
        
        # Plot
        plot_classification_results(class_predictions, all_actuals, all_predictions, class_history, output_dir, logger)
        
        # Save results
        class_metrics_df = pd.DataFrame([class_metrics])
        class_metrics_df.to_csv(output_dir / 'tables' / 'transformer_classification_results.csv', index=False)
        logger.info("Saved: transformer_classification_results.csv")
        
        class_predictions.to_csv(output_dir / 'predictions' / 'transformer_classification_predictions.csv', index=False)
        logger.info("Saved: transformer_classification_predictions.csv")
        
        # ====================================================================
        # TRAINING HISTORY
        # ====================================================================
        logger.info("\nSaving training history...")
        
        history_rows = []
        for epoch in range(len(forecast_history['train_loss'])):
            history_rows.append({
                'task': 'forecasting',
                'epoch': epoch + 1,
                'train_loss': forecast_history['train_loss'][epoch],
                'val_loss': forecast_history['val_loss'][epoch]
            })
        
        for epoch in range(len(class_history['train_loss'])):
            history_rows.append({
                'task': 'classification',
                'epoch': epoch + 1,
                'train_loss': class_history['train_loss'][epoch],
                'val_loss': class_history['val_loss'][epoch]
            })
        
        history_df = pd.DataFrame(history_rows)
        history_df.to_csv(output_dir / 'tables' / 'transformer_training_history.csv', index=False)
        logger.info("Saved: transformer_training_history.csv")
        
        # ====================================================================
        # SUMMARY
        # ====================================================================
        logger.info("\n" + "=" * 70)
        logger.info("EXPERIMENT COMPLETE")
        logger.info("=" * 70)
        logger.info(f"All outputs saved to: {output_dir}")
        logger.info(f"Log file: {log_path}")
        
    except Exception as e:
        logger.error(f"ERROR: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
