"""
Real Weather + Electricity Dataset Benchmark Runner

This module runs the full LLM time series benchmark pipeline on the processed
real electricity and weather dataset, which includes:
- Multivariate time series (50 timesteps, 5 features)
- Forecasting task: predict next day electricity consumption
- Classification task: classify consumption level (low/medium/high)

The runner preserves existing synthetic dataset workflow and saves all outputs
to outputs/real_weather/ directory hierarchy.

Usage:
    python src/run_real_weather_benchmark.py

Output structure:
    outputs/real_weather/
        ├── checkpoints/        # Model checkpoints
        ├── logs/               # Experiment log files
        ├── plots/              # Visualization plots
        ├── tables/             # Results CSV and JSON
        └── predictions/        # Detailed predictions CSV
"""

import sys
import json
import csv
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional
import logging

import sys
import json
import csv
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional
import logging

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from preprocessing.windowing import train_test_split_windows
from preprocessing.normalize import normalize_data, Normalizer
from methods.direct_query import DirectQueryForecasting, DirectQueryClassification
from methods.prompt_design import PromptDesignForecasting, PromptDesignClassification
from methods.tokenization import TokenizationForecasting, TokenizationClassification
from evaluation.metrics import compute_metrics
from evaluation.plots import TimeSeriesPlotter
from utils.helpers import get_output_dir, get_data_dir, ensure_dir_exists
from utils.logger import StructuredLogger

# Try to import LSTM - it's optional if torch is not installed
try:
    from baselines.lstm import LSTMModel, LSTMTrainer
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ============================================================================
# Configuration
# ============================================================================

class RealWeatherConfig:
    """Configuration for real weather dataset experiments."""
    
    # Data - Find project root by looking for the data directory
    # src/ -> llm_timeseries_benchmark/
    SRC_DIR = Path(__file__).parent  # src/
    PROJECT_ROOT = SRC_DIR.parent    # llm_timeseries_benchmark/
    DATA_DIR = PROJECT_ROOT / 'data' / 'processed'
    OUTPUT_BASE_DIR = PROJECT_ROOT / 'outputs' / 'real_weather'
    
    # Dataset files
    FORECASTING_DATA_FILE = 'real_forecasting_data.npy'
    FORECASTING_TARGETS_FILE = 'real_forecasting_targets.npy'
    CLASSIFICATION_DATA_FILE = 'real_classification_data.npy'
    CLASSIFICATION_LABELS_FILE = 'real_classification_labels.npy'
    
    # Experiment parameters
    TRAIN_RATIO = 0.8  # 80% train, 20% test (chronological split)
    
    # LSTM parameters
    LSTM_EPOCHS = 50
    LSTM_HIDDEN_SIZE = 64
    LSTM_BATCH_SIZE = 32
    LSTM_LEARNING_RATE = 0.001
    
    # Feature index for heuristic methods (daily consumption is index 4)
    UNIVARIATE_FEATURE_INDEX = 4
    
    # Methods to run (LSTM only included if torch is available)
    METHODS = (['lstm', 'direct_query', 'prompt_design', 'tokenization'] 
               if HAS_TORCH else ['direct_query', 'prompt_design', 'tokenization'])
    TASKS = ['forecasting', 'classification']


# ============================================================================
# Data Loading and Splitting
# ============================================================================

class RealWeatherDataLoader:
    """
    Loader for real weather + electricity dataset.
    
    Handles:
    - Loading preprocessed .npy files
    - Chronological train/test splitting (no shuffling)
    - Normalization
    - Feature extraction for heuristic methods
    """
    
    def __init__(self, logger: logging.Logger = None):
        """Initialize loader."""
        self.logger = logger or logging.getLogger(__name__)
        self.config = RealWeatherConfig()
    
    def load_forecasting(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load forecasting data and targets.
        
        Returns:
            Tuple: (X, y) with shapes (1383, 50, 5) and (1383,)
        """
        self.logger.info("Loading real forecasting dataset...")
        
        X_path = self.config.DATA_DIR / self.config.FORECASTING_DATA_FILE
        y_path = self.config.DATA_DIR / self.config.FORECASTING_TARGETS_FILE
        
        if not X_path.exists() or not y_path.exists():
            raise FileNotFoundError(
                f"Forecasting data files not found in {self.config.DATA_DIR}\n"
                f"Missing: {X_path} or {y_path}\n"
                f"Please run: python src/preprocessing/real_weather_electricity.py"
            )
        
        X = np.load(str(X_path)).astype(np.float32)
        y = np.load(str(y_path)).astype(np.float32)
        
        self.logger.info(f"Loaded forecasting data: X shape {X.shape}, y shape {y.shape}")
        return X, y
    
    def load_classification(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load classification data and labels.
        
        Returns:
            Tuple: (X, y) with shapes (1383, 50, 5) and (1383,)
        """
        self.logger.info("Loading real classification dataset...")
        
        X_path = self.config.DATA_DIR / self.config.CLASSIFICATION_DATA_FILE
        y_path = self.config.DATA_DIR / self.config.CLASSIFICATION_LABELS_FILE
        
        if not X_path.exists() or not y_path.exists():
            raise FileNotFoundError(
                f"Classification data files not found in {self.config.DATA_DIR}\n"
                f"Missing: {X_path} or {y_path}\n"
                f"Please run: python src/preprocessing/real_weather_electricity.py"
            )
        
        X = np.load(str(X_path)).astype(np.float32)
        y = np.load(str(y_path)).astype(np.int64)
        
        self.logger.info(f"Loaded classification data: X shape {X.shape}, y shape {y.shape}")
        return X, y
    
    def split_chronological(self, X: np.ndarray, y: np.ndarray, 
                          train_ratio: float = 0.8) -> Tuple[np.ndarray, np.ndarray, 
                                                             np.ndarray, np.ndarray]:
        """
        Split data chronologically (first 80% train, last 20% test).
        
        Args:
            X: Input data.
            y: Target data.
            train_ratio: Train/test split ratio.
        
        Returns:
            Tuple: (X_train, X_test, y_train, y_test)
        """
        n_samples = len(X)
        split_idx = int(n_samples * train_ratio)
        
        X_train = X[:split_idx]
        X_test = X[split_idx:]
        y_train = y[:split_idx]
        y_test = y[split_idx:]
        
        self.logger.info(
            f"Chronological split: {split_idx} train samples, "
            f"{n_samples - split_idx} test samples"
        )
        
        return X_train, X_test, y_train, y_test
    
    def normalize_data(self, X_train: np.ndarray, X_test: np.ndarray, 
                      y_train: np.ndarray, y_test: np.ndarray,
                      task: str = 'forecasting') -> Tuple[np.ndarray, np.ndarray, 
                                                          np.ndarray, np.ndarray]:
        """
        Normalize data using training set statistics.
        
        Args:
            X_train, X_test, y_train, y_test: Train/test data.
            task: Task type ('forecasting' or 'classification').
        
        Returns:
            Tuple: (X_train_norm, X_test_norm, y_train_norm, y_test_norm)
        """
        if task == 'forecasting':
            # Normalize features independently
            X_train_flat = X_train.reshape(-1)
            normalizer = Normalizer(method='minmax')
            normalizer.fit(X_train_flat)
            
            X_train_norm = normalizer.normalize(X_train)
            X_test_norm = normalizer.normalize(X_test)
            y_train_norm = normalizer.normalize(y_train.reshape(-1)).flatten()
            y_test_norm = normalizer.normalize(y_test.reshape(-1)).flatten()
            
            self.logger.info("Normalized forecasting data (minmax)")
            return X_train_norm, X_test_norm, y_train_norm, y_test_norm
        else:
            # For classification, normalize features
            X_train_flat = X_train.reshape(-1)
            normalizer = Normalizer(method='minmax')
            normalizer.fit(X_train_flat)
            
            X_train_norm = normalizer.normalize(X_train)
            X_test_norm = normalizer.normalize(X_test)
            
            self.logger.info("Normalized classification data (minmax)")
            return X_train_norm, X_test_norm, y_train, y_test
    
    def extract_univariate(self, X: np.ndarray, feature_idx: int = 4) -> np.ndarray:
        """
        Extract univariate feature for heuristic methods.
        
        Args:
            X: Multivariate input of shape (n_samples, seq_length, n_features).
            feature_idx: Feature index to extract (default 4 = daily consumption).
        
        Returns:
            np.ndarray: Univariate sequences of shape (n_samples, seq_length).
        """
        if X.ndim != 3:
            raise ValueError(f"Expected 3D input, got {X.ndim}D")
        
        X_univariate = X[:, :, feature_idx].astype(np.float32)
        return X_univariate


# ============================================================================
# Method Runners
# ============================================================================

class MethodRunner:
    """Base class for running different methods."""
    
    def __init__(self, logger: logging.Logger = None):
        """Initialize runner."""
        self.logger = logger or logging.getLogger(__name__)
        self.config = RealWeatherConfig()
    
    def run_lstm(self, X_train: np.ndarray, y_train: np.ndarray, 
                X_test: np.ndarray, y_test: np.ndarray, 
                task: str) -> Dict:
        """
        Run LSTM baseline.
        
        Args:
            X_train, X_test, y_train, y_test: Train/test data.
            task: Task type.
        
        Returns:
            Dict: Results with predictions and metrics.
        """
        self.logger.info(f"Running LSTM for {task}...")
        
        # Ensure 3D shape for LSTM
        if len(X_train.shape) == 2:
            X_train = X_train[:, :, np.newaxis]
            X_test = X_test[:, :, np.newaxis]
        
        input_size = X_train.shape[-1]
        output_size = 1 if task == 'forecasting' else len(np.unique(y_train))
        
        self.logger.info(f"LSTM input_size={input_size}, output_size={output_size}")
        
        # Create and train model
        model = LSTMModel(
            input_size=input_size,
            hidden_size=self.config.LSTM_HIDDEN_SIZE,
            output_size=output_size,
            task=task
        )
        trainer = LSTMTrainer(model, task=task, 
                             learning_rate=self.config.LSTM_LEARNING_RATE)
        
        history = trainer.train(
            X_train, y_train,
            X_val=X_test, y_val=y_test,
            epochs=self.config.LSTM_EPOCHS,
            batch_size=self.config.LSTM_BATCH_SIZE,
            verbose=True
        )
        
        # Predict
        y_pred = trainer.predict(X_test)
        if task == 'classification':
            y_pred = np.argmax(y_pred, axis=1)
        else:
            y_pred = y_pred.flatten()
        
        # Save checkpoint
        checkpoint_dir = self.config.OUTPUT_BASE_DIR / 'checkpoints'
        checkpoint_path = checkpoint_dir / f'lstm_{task}_model.pth'
        trainer.save_model(str(checkpoint_path))
        self.logger.info(f"Saved LSTM checkpoint to {checkpoint_path}")
        
        metrics = compute_metrics(y_test, y_pred, task=task)
        
        return {
            'method': 'lstm',
            'task': task,
            'y_pred': y_pred,
            'y_test': y_test,
            'metrics': metrics,
            'history': history
        }
    
    def run_direct_query(self, X_train: np.ndarray, y_train: np.ndarray,
                        X_test: np.ndarray, y_test: np.ndarray,
                        task: str) -> Dict:
        """
        Run Direct Query method.
        
        Args:
            X_train, X_test, y_train, y_test: Train/test data (univariate).
            task: Task type.
        
        Returns:
            Dict: Results with predictions and metrics.
        """
        self.logger.info(f"Running Direct Query for {task}...")
        
        if task == 'forecasting':
            method = DirectQueryForecasting()
            y_pred = method.predict_batch(X_test)
        else:
            n_classes = len(np.unique(y_train))
            method = DirectQueryClassification(n_classes=n_classes)
            method.fit(X_train, y_train)
            y_pred = method.predict_batch(X_test)
        
        metrics = compute_metrics(y_test, y_pred, task=task)
        
        return {
            'method': 'direct_query',
            'task': task,
            'y_pred': y_pred,
            'y_test': y_test,
            'metrics': metrics
        }
    
    def run_prompt_design(self, X_train: np.ndarray, y_train: np.ndarray,
                         X_test: np.ndarray, y_test: np.ndarray,
                         task: str) -> Dict:
        """
        Run Prompt Design method.
        
        Args:
            X_train, X_test, y_train, y_test: Train/test data (univariate).
            task: Task type.
        
        Returns:
            Dict: Results with predictions and metrics.
        """
        self.logger.info(f"Running Prompt Design for {task}...")
        
        if task == 'forecasting':
            method = PromptDesignForecasting()
            y_pred = method.predict_batch(X_test)
        else:
            n_classes = len(np.unique(y_train))
            method = PromptDesignClassification(n_classes=n_classes)
            method.fit(X_train, y_train)
            y_pred = method.predict_batch(X_test)
        
        metrics = compute_metrics(y_test, y_pred, task=task)
        
        return {
            'method': 'prompt_design',
            'task': task,
            'y_pred': y_pred,
            'y_test': y_test,
            'metrics': metrics
        }
    
    def run_tokenization(self, X_train: np.ndarray, y_train: np.ndarray,
                        X_test: np.ndarray, y_test: np.ndarray,
                        task: str) -> Dict:
        """
        Run Tokenization method.
        
        Args:
            X_train, X_test, y_train, y_test: Train/test data (univariate).
            task: Task type.
        
        Returns:
            Dict: Results with predictions and metrics.
        """
        self.logger.info(f"Running Tokenization for {task}...")
        
        if task == 'forecasting':
            method = TokenizationForecasting(n_tokens=20)
            method.fit(X_train)
            y_pred = method.predict_batch(X_test)
        else:
            n_classes = len(np.unique(y_train))
            method = TokenizationClassification(n_tokens=20, n_classes=n_classes)
            method.fit(X_train, y_train)
            y_pred = method.predict_batch(X_test)
        
        metrics = compute_metrics(y_test, y_pred, task=task)
        
        return {
            'method': 'tokenization',
            'task': task,
            'y_pred': y_pred,
            'y_test': y_test,
            'metrics': metrics
        }


# ============================================================================
# Output Saving
# ============================================================================

class OutputSaver:
    """Handles saving results, predictions, and plots."""
    
    def __init__(self, logger: logging.Logger = None):
        """Initialize saver."""
        self.logger = logger or logging.getLogger(__name__)
        self.config = RealWeatherConfig()
    
    def save_results(self, result: Dict, task: str) -> Dict[str, str]:
        """
        Save metrics and generate plots.
        
        Args:
            result: Result dict from method runner.
            task: Task type.
        
        Returns:
            Dict: Paths to saved files.
        """
        method = result['method']
        
        # Save metrics CSV
        tables_dir = self.config.OUTPUT_BASE_DIR / 'tables'
        tables_dir.mkdir(parents=True, exist_ok=True)
        
        metrics_csv_path = tables_dir / f'{task}_{method}_metrics.csv'
        with open(metrics_csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['metric', 'value'])
            for metric, value in result['metrics'].items():
                writer.writerow([metric, float(value)])
        
        self.logger.info(f"Saved metrics to {metrics_csv_path}")
        
        # Save metrics JSON
        metrics_json_path = tables_dir / f'{task}_{method}_metrics.json'
        with open(metrics_json_path, 'w') as f:
            json.dump({
                'method': method,
                'task': task,
                'metrics': {k: float(v) for k, v in result['metrics'].items()}
            }, f, indent=2)
        
        self.logger.info(f"Saved metrics JSON to {metrics_json_path}")
        
        return {
            'metrics_csv': str(metrics_csv_path),
            'metrics_json': str(metrics_json_path)
        }
    
    def save_predictions(self, result: Dict, task: str) -> str:
        """
        Save detailed predictions to CSV.
        
        Args:
            result: Result dict from method runner.
            task: Task type.
        
        Returns:
            str: Path to saved predictions file.
        """
        method = result['method']
        predictions_dir = self.config.OUTPUT_BASE_DIR / 'predictions'
        predictions_dir.mkdir(parents=True, exist_ok=True)
        
        pred_path = predictions_dir / f'{task}_{method}_predictions.csv'
        
        y_test = result['y_test'].flatten()
        y_pred = result['y_pred'].flatten()
        
        df = pd.DataFrame({
            'actual': y_test,
            'predicted': y_pred,
            'error': np.abs(y_test - y_pred) if task == 'forecasting' else np.equal(y_test, y_pred).astype(int)
        })
        
        df.to_csv(pred_path, index=False)
        self.logger.info(f"Saved predictions to {pred_path}")
        
        return str(pred_path)
    
    def save_plots(self, result: Dict, task: str) -> Dict[str, str]:
        """
        Generate and save visualization plots.
        
        Args:
            result: Result dict from method runner.
            task: Task type.
        
        Returns:
            Dict: Paths to saved plots.
        """
        method = result['method']
        plots_dir = self.config.OUTPUT_BASE_DIR / 'plots'
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        plot_paths = {}
        
        if task == 'forecasting':
            # Actual vs predicted plot
            plot_path = plots_dir / f'real_{task}_{method}_actual_vs_predicted.png'
            TimeSeriesPlotter.plot_forecasting_results(
                result['y_test'],
                result['y_pred'],
                method_name=f"{method.upper()} - Real {task.capitalize()}",
                save_path=str(plot_path)
            )
            self.logger.info(f"Saved forecasting plot to {plot_path}")
            plot_paths['actual_vs_predicted'] = str(plot_path)
            
            # Error distribution plot
            error_plot_path = plots_dir / f'real_{task}_{method}_error_distribution.png'
            errors = np.abs(result['y_test'] - result['y_pred'])
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(errors, bins=30, edgecolor='black', alpha=0.7)
            ax.set_xlabel('Absolute Error', fontsize=12)
            ax.set_ylabel('Frequency', fontsize=12)
            ax.set_title(f'Forecasting Error Distribution - {method.upper()}', 
                        fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(error_plot_path, dpi=150)
            plt.close()
            self.logger.info(f"Saved error distribution plot to {error_plot_path}")
            plot_paths['error_distribution'] = str(error_plot_path)
        
        else:  # classification
            # Confusion matrix plot
            conf_mat_path = plots_dir / f'real_{task}_{method}_confusion_matrix.png'
            TimeSeriesPlotter.plot_confusion_matrix(
                result['y_test'],
                result['y_pred'],
                method_name=f"{method.upper()} - Real {task.capitalize()}",
                save_path=str(conf_mat_path)
            )
            self.logger.info(f"Saved confusion matrix to {conf_mat_path}")
            plot_paths['confusion_matrix'] = str(conf_mat_path)
            
            # Class distribution plot
            class_dist_path = plots_dir / f'real_{task}_{method}_class_distribution.png'
            import matplotlib.pyplot as plt
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            # True class distribution
            unique_true, counts_true = np.unique(result['y_test'], return_counts=True)
            ax1.bar(unique_true, counts_true, color='skyblue', edgecolor='black')
            ax1.set_xlabel('Class', fontsize=12)
            ax1.set_ylabel('Count', fontsize=12)
            ax1.set_title('True Class Distribution', fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3, axis='y')
            
            # Predicted class distribution
            unique_pred, counts_pred = np.unique(result['y_pred'], return_counts=True)
            ax2.bar(unique_pred, counts_pred, color='lightcoral', edgecolor='black')
            ax2.set_xlabel('Class', fontsize=12)
            ax2.set_ylabel('Count', fontsize=12)
            ax2.set_title('Predicted Class Distribution', fontsize=12, fontweight='bold')
            ax2.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            plt.savefig(class_dist_path, dpi=150)
            plt.close()
            self.logger.info(f"Saved class distribution plot to {class_dist_path}")
            plot_paths['class_distribution'] = str(class_dist_path)
        
        return plot_paths


# ============================================================================
# Main Benchmark Pipeline
# ============================================================================

def main():
    """
    Run the complete real weather benchmark pipeline.
    
    Tasks:
    1. Load and preprocess real dataset
    2. Run all methods on both tasks
    3. Save results, predictions, and plots
    4. Generate comprehensive log
    """
    
    # Setup logging
    logs_dir = RealWeatherConfig.OUTPUT_BASE_DIR / 'logs'
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / 'real_weather_benchmark.log'
    
    logger = StructuredLogger(
        name='real_weather_benchmark',
        log_file=str(log_file),
        level=logging.INFO
    ).logger
    
    logger.info("=" * 80)
    logger.info("Real Weather + Electricity Dataset Benchmark")
    logger.info("=" * 80)
    
    if not HAS_TORCH:
        logger.warning("PyTorch not found. LSTM baseline will be skipped.")
        logger.warning("To enable LSTM, install torch: pip install torch")
    
    try:
        # Initialize components
        loader = RealWeatherDataLoader(logger)
        runner = MethodRunner(logger)
        saver = OutputSaver(logger)
        
        # Load and process data
        logger.info("\n" + "=" * 80)
        logger.info("LOADING AND PREPROCESSING DATA")
        logger.info("=" * 80)
        
        # Forecasting data
        X_fore, y_fore = loader.load_forecasting()
        X_fore_train, X_fore_test, y_fore_train, y_fore_test = loader.split_chronological(
            X_fore, y_fore, train_ratio=RealWeatherConfig.TRAIN_RATIO
        )
        X_fore_train, X_fore_test, y_fore_train, y_fore_test = loader.normalize_data(
            X_fore_train, X_fore_test, y_fore_train, y_fore_test, task='forecasting'
        )
        
        # Classification data
        X_clf, y_clf = loader.load_classification()
        X_clf_train, X_clf_test, y_clf_train, y_clf_test = loader.split_chronological(
            X_clf, y_clf, train_ratio=RealWeatherConfig.TRAIN_RATIO
        )
        X_clf_train, X_clf_test, y_clf_train, y_clf_test = loader.normalize_data(
            X_clf_train, X_clf_test, y_clf_train, y_clf_test, task='classification'
        )
        
        logger.info(f"\nForecasting task:")
        logger.info(f"  Train: X {X_fore_train.shape}, y {y_fore_train.shape}")
        logger.info(f"  Test:  X {X_fore_test.shape}, y {y_fore_test.shape}")
        
        logger.info(f"\nClassification task:")
        logger.info(f"  Train: X {X_clf_train.shape}, y {y_clf_train.shape}")
        logger.info(f"  Test:  X {X_clf_test.shape}, y {y_clf_test.shape}")
        logger.info(f"  Classes: {np.unique(y_clf_train)} (0=low, 1=medium, 2=high)")
        
        # Run experiments
        all_results = {'forecasting': {}, 'classification': {}}
        
        logger.info("\n" + "=" * 80)
        logger.info("RUNNING FORECASTING EXPERIMENTS")
        logger.info("=" * 80)
        
        for method in RealWeatherConfig.METHODS:
            logger.info(f"\nMethod: {method}")
            
            if method == 'lstm':
                result = runner.run_lstm(
                    X_fore_train, y_fore_train,
                    X_fore_test, y_fore_test,
                    'forecasting'
                )
            else:
                # Use univariate feature for heuristic methods
                X_fore_train_uni = loader.extract_univariate(X_fore_train)
                X_fore_test_uni = loader.extract_univariate(X_fore_test)
                
                if method == 'direct_query':
                    result = runner.run_direct_query(
                        X_fore_train_uni, y_fore_train,
                        X_fore_test_uni, y_fore_test,
                        'forecasting'
                    )
                elif method == 'prompt_design':
                    result = runner.run_prompt_design(
                        X_fore_train_uni, y_fore_train,
                        X_fore_test_uni, y_fore_test,
                        'forecasting'
                    )
                elif method == 'tokenization':
                    result = runner.run_tokenization(
                        X_fore_train_uni, y_fore_train,
                        X_fore_test_uni, y_fore_test,
                        'forecasting'
                    )
            
            # Save results
            result_paths = saver.save_results(result, 'forecasting')
            saver.save_predictions(result, 'forecasting')
            plot_paths = saver.save_plots(result, 'forecasting')
            
            logger.info(f"Metrics: {result['metrics']}")
            all_results['forecasting'][method] = result['metrics']
        
        logger.info("\n" + "=" * 80)
        logger.info("RUNNING CLASSIFICATION EXPERIMENTS")
        logger.info("=" * 80)
        
        for method in RealWeatherConfig.METHODS:
            logger.info(f"\nMethod: {method}")
            
            if method == 'lstm':
                result = runner.run_lstm(
                    X_clf_train, y_clf_train,
                    X_clf_test, y_clf_test,
                    'classification'
                )
            else:
                # Use univariate feature for heuristic methods
                X_clf_train_uni = loader.extract_univariate(X_clf_train)
                X_clf_test_uni = loader.extract_univariate(X_clf_test)
                
                if method == 'direct_query':
                    result = runner.run_direct_query(
                        X_clf_train_uni, y_clf_train,
                        X_clf_test_uni, y_clf_test,
                        'classification'
                    )
                elif method == 'prompt_design':
                    result = runner.run_prompt_design(
                        X_clf_train_uni, y_clf_train,
                        X_clf_test_uni, y_clf_test,
                        'classification'
                    )
                elif method == 'tokenization':
                    result = runner.run_tokenization(
                        X_clf_train_uni, y_clf_train,
                        X_clf_test_uni, y_clf_test,
                        'classification'
                    )
            
            # Save results
            result_paths = saver.save_results(result, 'classification')
            saver.save_predictions(result, 'classification')
            plot_paths = saver.save_plots(result, 'classification')
            
            logger.info(f"Metrics: {result['metrics']}")
            all_results['classification'][method] = result['metrics']
        
        # Summary
        logger.info("\n" + "=" * 80)
        logger.info("SUMMARY")
        logger.info("=" * 80)
        
        logger.info("\nForecasting Results:")
        for method, metrics in all_results['forecasting'].items():
            logger.info(f"  {method:15} MAE={metrics.get('mae', 0):.4f}  "
                       f"RMSE={metrics.get('rmse', 0):.4f}")
        
        logger.info("\nClassification Results:")
        for method, metrics in all_results['classification'].items():
            logger.info(f"  {method:15} Acc={metrics.get('accuracy', 0):.4f}  "
                       f"F1={metrics.get('f1', 0):.4f}")
        
        logger.info(f"\nAll outputs saved to: {RealWeatherConfig.OUTPUT_BASE_DIR}")
        logger.info("=" * 80)
        logger.info("Benchmark completed successfully!")
        logger.info("=" * 80)
        
    except Exception as e:
        logger.error(f"Error during benchmark: {str(e)}", exc_info=True)
        raise


if __name__ == '__main__':
    main()
