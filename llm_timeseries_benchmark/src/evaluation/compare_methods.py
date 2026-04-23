"""
Method comparison and benchmarking utilities.

This module provides functions to run all methods on a dataset, aggregate results,
and save comprehensive comparison tables.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import json
import time
import sys

# Handle imports for both direct execution and package import
try:
    from preprocessing.loader import DataLoader
    from baselines.lstm import LSTMModel, LSTMTrainer
    from methods.direct_query import DirectQueryForecasting, DirectQueryClassification
    from methods.prompt_design import PromptDesignForecasting, PromptDesignClassification
    from methods.tokenization import TokenizationForecasting, TokenizationClassification
    from methods.finetune_llm import create_finetuner
    from methods.model_integration import create_hybrid_model
    from .metrics import ForecastingMetrics, ClassificationMetrics, compute_metrics
    from .plots import TimeSeriesPlotter, plot_results
except ImportError:
    from ..preprocessing.loader import DataLoader
    from ..baselines.lstm import LSTMModel, LSTMTrainer
    from ..methods.direct_query import DirectQueryForecasting, DirectQueryClassification
    from ..methods.prompt_design import PromptDesignForecasting, PromptDesignClassification
    from ..methods.tokenization import TokenizationForecasting, TokenizationClassification
    from ..methods.finetune_llm import create_finetuner
    from ..methods.model_integration import create_hybrid_model
    from .metrics import ForecastingMetrics, ClassificationMetrics, compute_metrics
    from .plots import TimeSeriesPlotter, plot_results

try:
    from utils.helpers import get_output_dir
except ImportError:
    from ..utils.helpers import get_output_dir


def _to_serializable(value):
    """Convert numpy values into plain Python types for JSON output."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _to_serializable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_serializable(v) for v in value]
    return value


class MethodBenchmark:
    """
    Benchmarks multiple methods on a single task and dataset.
    """
    
    def __init__(self, task: str, device: str = 'cpu'):
        """
        Initialize benchmark.
        
        Args:
            task: Task type ('forecasting' or 'classification').
            device: Device ('cpu' or 'cuda').
        """
        if task not in ['forecasting', 'classification']:
            raise ValueError(f"Task must be 'forecasting' or 'classification', got {task}")
        
        self.task = task
        self.device = device
        self.results = {}
        self.predictions = {}
        self.models = {}
    
    def run_lstm_baseline(self,
                         X_train: np.ndarray,
                         y_train: np.ndarray,
                         X_test: np.ndarray,
                         y_test: np.ndarray,
                         epochs: int = 50,
                         batch_size: int = 32,
                         verbose: bool = False) -> Dict[str, float]:
        """
        Run LSTM baseline.
        
        Args:
            X_train: Training inputs.
            y_train: Training targets.
            X_test: Test inputs.
            y_test: Test targets.
            epochs: Training epochs.
            batch_size: Batch size.
            verbose: Print progress.
        
        Returns:
            Dict: Evaluation metrics.
        """
        print("Running LSTM baseline...")
        start_time = time.time()
        
        # Reshape for LSTM (add feature dimension)
        if len(X_train.shape) == 2:
            X_train = X_train[:, :, np.newaxis]
            X_test = X_test[:, :, np.newaxis]
        
        input_size = X_train.shape[-1]
        
        if self.task == 'forecasting':
            output_size = 1
        else:  # classification
            output_size = len(np.unique(y_train))
        
        # Create model
        model = LSTMModel(
            input_size=input_size,
            hidden_size=64,
            n_layers=1,
            output_size=output_size,
            task=self.task
        )
        
        trainer = LSTMTrainer(model, task=self.task, device=self.device)
        
        # Train
        history = trainer.train(X_train, y_train, X_val=X_test, y_val=y_test,
                              epochs=epochs, batch_size=batch_size, verbose=verbose)
        
        # Predict
        y_pred = trainer.predict(X_test)
        
        if self.task == 'forecasting':
            y_pred = y_pred.flatten()
        else:
            y_pred = np.argmax(y_pred, axis=1)
        
        elapsed = time.time() - start_time
        
        # Compute metrics
        metrics = compute_metrics(y_test, y_pred, task=self.task)
        metrics['time'] = elapsed
        
        self.results['lstm'] = metrics
        self.predictions['lstm'] = (y_test, y_pred)
        self.models['lstm'] = trainer
        
        print(f"  LSTM completed in {elapsed:.2f}s")
        return metrics
    
    def run_direct_query(self,
                        X_test: np.ndarray,
                        y_test: np.ndarray) -> Dict[str, float]:
        """
        Run Direct Query method.
        
        Args:
            X_test: Test inputs.
            y_test: Test targets (for evaluation only).
        
        Returns:
            Dict: Evaluation metrics.
        """
        print("Running Direct Query...")
        start_time = time.time()
        
        if self.task == 'forecasting':
            method = DirectQueryForecasting()
            y_pred = method.predict_batch(X_test)
        else:
            n_classes = len(np.unique(y_test))
            method = DirectQueryClassification(n_classes=n_classes)
            y_pred = method.predict_batch(X_test)
        
        elapsed = time.time() - start_time
        
        metrics = compute_metrics(y_test, y_pred, task=self.task)
        metrics['time'] = elapsed
        
        self.results['direct_query'] = metrics
        self.predictions['direct_query'] = (y_test, y_pred)
        self.models['direct_query'] = method
        
        print(f"  Direct Query completed in {elapsed:.2f}s")
        return metrics
    
    def run_prompt_design(self,
                         X_test: np.ndarray,
                         y_test: np.ndarray) -> Dict[str, float]:
        """
        Run Prompt Design method.
        
        Args:
            X_test: Test inputs.
            y_test: Test targets (for evaluation only).
        
        Returns:
            Dict: Evaluation metrics.
        """
        print("Running Prompt Design...")
        start_time = time.time()
        
        if self.task == 'forecasting':
            method = PromptDesignForecasting()
            y_pred = method.predict_batch(X_test)
        else:
            n_classes = len(np.unique(y_test))
            method = PromptDesignClassification(n_classes=n_classes)
            y_pred = method.predict_batch(X_test)
        
        elapsed = time.time() - start_time
        
        metrics = compute_metrics(y_test, y_pred, task=self.task)
        metrics['time'] = elapsed
        
        self.results['prompt_design'] = metrics
        self.predictions['prompt_design'] = (y_test, y_pred)
        self.models['prompt_design'] = method
        
        print(f"  Prompt Design completed in {elapsed:.2f}s")
        return metrics
    
    def run_tokenization(self,
                        X_train: np.ndarray,
                        y_train: np.ndarray,
                        X_test: np.ndarray,
                        y_test: np.ndarray) -> Dict[str, float]:
        """
        Run Tokenization method.
        
        Args:
            X_train: Training inputs.
            y_train: Training targets.
            X_test: Test inputs.
            y_test: Test targets.
        
        Returns:
            Dict: Evaluation metrics.
        """
        print("Running Tokenization...")
        start_time = time.time()
        
        if self.task == 'forecasting':
            method = TokenizationForecasting(n_tokens=10)
            method.fit(X_train)
            y_pred = method.predict_batch(X_test)
        else:
            n_classes = len(np.unique(y_train))
            method = TokenizationClassification(n_tokens=10, n_classes=n_classes)
            method.fit(X_train, y_train)
            y_pred = method.predict_batch(X_test)
        
        elapsed = time.time() - start_time
        
        metrics = compute_metrics(y_test, y_pred, task=self.task)
        metrics['time'] = elapsed
        
        self.results['tokenization'] = metrics
        self.predictions['tokenization'] = (y_test, y_pred)
        self.models['tokenization'] = method
        
        print(f"  Tokenization completed in {elapsed:.2f}s")
        return metrics
    
    def run_all_methods(self,
                       X_train: np.ndarray,
                       y_train: np.ndarray,
                       X_test: np.ndarray,
                       y_test: np.ndarray,
                       lstm_epochs: int = 50,
                       include_placeholders: bool = False) -> Dict[str, Dict[str, float]]:
        """
        Run all available methods.
        
        Args:
            X_train: Training inputs.
            y_train: Training targets.
            X_test: Test inputs.
            y_test: Test targets.
            lstm_epochs: Number of LSTM training epochs.
            include_placeholders: Whether to include placeholder methods.
        
        Returns:
            Dict: Results for all methods.
        """
        print(f"\n{'='*60}")
        print(f"Running all methods for {self.task} task")
        print(f"{'='*60}\n")
        
        # Run implemented methods
        self.run_lstm_baseline(X_train, y_train, X_test, y_test, epochs=lstm_epochs)
        self.run_direct_query(X_test, y_test)
        self.run_prompt_design(X_test, y_test)
        self.run_tokenization(X_train, y_train, X_test, y_test)
        
        if include_placeholders:
            print("Running placeholder methods (not fully implemented)...")
            self.results['finetune_llm'] = {'note': 'Placeholder not implemented'}
            self.results['model_integration'] = {'note': 'Placeholder not implemented'}
        
        return self.results
    
    def generate_comparison_table(self) -> pd.DataFrame:
        """
        Generate a comparison table from results.
        
        Returns:
            pd.DataFrame: Comparison table.
        """
        df_data = []
        
        for method_name, metrics in self.results.items():
            row = {'Method': method_name}
            row.update(metrics)
            df_data.append(row)
        
        df = pd.DataFrame(df_data)
        return df
    
    def save_results(self, output_dir: str = None) -> Tuple[str, str]:
        """
        Save results to CSV and JSON.
        
        Args:
            output_dir: Output directory for results.
        
        Returns:
            Tuple: (csv_path, json_path)
        """
        if output_dir is None:
            output_dir = get_output_dir('tables')
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save as CSV
        df = self.generate_comparison_table()
        csv_path = output_dir / f'{self.task}_results.csv'
        df.to_csv(csv_path, index=False)
        print(f"Saved results to {csv_path}")
        
        # Save as JSON
        json_path = output_dir / f'{self.task}_results.json'
        with open(json_path, 'w') as f:
            json.dump(_to_serializable(self.results), f, indent=2)
        print(f"Saved results to {json_path}")
        
        return str(csv_path), str(json_path)
    
    def save_plots(self, output_dir: str = None) -> None:
        """
        Save visualization plots for all methods.
        
        Args:
            output_dir: Output directory for plots.
        """
        if output_dir is None:
            output_dir = get_output_dir('plots')
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Plot for each method
        for method_name, (y_true, y_pred) in self.predictions.items():
            plot_path = output_dir / f'{self.task}_{method_name}.png'
            plot_results(y_true, y_pred, self.task, method_name=method_name, 
                        save_path=str(plot_path))
        
        # Method comparison plot
        if len(self.results) > 1:
            # Find a common metric
            metric_key = None
            if self.task == 'forecasting':
                metric_key = 'mae'
            else:
                metric_key = 'accuracy'
            
            if all(metric_key in r for r in self.results.values()):
                comparison_path = output_dir / f'{self.task}_comparison.png'
                TimeSeriesPlotter.plot_method_comparison(
                    self.results, 
                    metric=metric_key,
                    save_path=str(comparison_path)
                )
        
        print(f"Saved plots to {output_dir}")


def run_benchmark(task: str = 'forecasting',
                 data_dir: str = None,
                 output_dir: str = None,
                 input_length: int = 10,
                 lstm_epochs: int = 50) -> Dict[str, Dict[str, float]]:
    """
    Run complete benchmark on both tasks.
    
    Args:
        task: Task type ('forecasting' or 'classification').
        data_dir: Data directory.
        output_dir: Output directory for results.
        input_length: Window length for preprocessing.
        lstm_epochs: LSTM training epochs.
    
    Returns:
        Dict: Results from all methods.
    
    Example:
        >>> results = run_benchmark(task='forecasting')
    """
    # Load data
    loader = DataLoader(task=task, data_dir=data_dir)
    X_train, X_test, y_train, y_test = loader.load(input_length=input_length)
    
    print(f"\nData loaded successfully:")
    print(f"  Task: {task}")
    print(f"  X_train shape: {X_train.shape}")
    print(f"  X_test shape: {X_test.shape}")
    print(f"  y_train shape: {y_train.shape}")
    print(f"  y_test shape: {y_test.shape}\n")
    
    # Run benchmark
    benchmark = MethodBenchmark(task=task)
    results = benchmark.run_all_methods(X_train, y_train, X_test, y_test, 
                                       lstm_epochs=lstm_epochs)
    
    # Save results and plots
    if output_dir is None:
        output_dir = get_output_dir('tables')
    
    benchmark.save_results(output_dir)
    
    plots_dir = str(Path(output_dir).parent / 'plots')
    benchmark.save_plots(plots_dir)
    
    # Print summary
    print(f"\n{'='*60}")
    print("BENCHMARK RESULTS")
    print(f"{'='*60}")
    df = benchmark.generate_comparison_table()
    print(df.to_string())
    print(f"{'='*60}\n")
    
    return results
