"""
Plotting utilities for the LLM timeseries benchmark project.

This module provides functions to visualize forecasting and classification results.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, List, Dict
from .metrics import ClassificationMetrics


class TimeSeriesPlotter:
    """
    Plotting utilities for time series visualization.
    """
    
    @staticmethod
    def plot_forecasting_results(y_true: np.ndarray,
                                y_pred: np.ndarray,
                                method_name: str = "Method",
                                save_path: Optional[str] = None,
                                figsize: tuple = (12, 6)) -> None:
        """
        Plot true vs predicted values for forecasting.
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
            method_name: Name of the method for title.
            save_path: Optional path to save the figure.
            figsize: Figure size as (width, height).
        
        Example:
            >>> plot_forecasting_results(y_test, predictions, method_name="LSTM")
        """
        y_true = np.asarray(y_true).flatten()
        y_pred = np.asarray(y_pred).flatten()
        
        fig, ax = plt.subplots(figsize=figsize)
        
        x = np.arange(len(y_true))
        ax.plot(x, y_true, 'o-', label='True', linewidth=2, markersize=4)
        ax.plot(x, y_pred, 's--', label='Predicted', linewidth=2, markersize=4)
        
        ax.set_xlabel('Sample', fontsize=12)
        ax.set_ylabel('Value', fontsize=12)
        ax.set_title(f'Time Series Forecasting: {method_name}', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150)
        
        plt.close()
    
    @staticmethod
    def plot_confusion_matrix(y_true: np.ndarray,
                             y_pred: np.ndarray,
                             method_name: str = "Method",
                             save_path: Optional[str] = None,
                             figsize: tuple = (8, 6)) -> None:
        """
        Plot confusion matrix for classification.
        
        Args:
            y_true: True class labels.
            y_pred: Predicted class labels.
            method_name: Name of the method for title.
            save_path: Optional path to save the figure.
            figsize: Figure size.
        
        Example:
            >>> plot_confusion_matrix(y_test, predictions, method_name="Direct Query")
        """
        cm = ClassificationMetrics.confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar_kws={'label': 'Count'})
        
        ax.set_xlabel('Predicted Class', fontsize=12)
        ax.set_ylabel('True Class', fontsize=12)
        ax.set_title(f'Confusion Matrix: {method_name}', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150)
        
        plt.close()
    
    @staticmethod
    def plot_method_comparison(results: Dict[str, Dict[str, float]],
                              metric: str = 'mae',
                              save_path: Optional[str] = None,
                              figsize: tuple = (10, 6)) -> None:
        """
        Plot comparison of multiple methods.
        
        Args:
            results: Dictionary mapping method names to metric dictionaries.
            metric: Metric to plot ('mae', 'rmse', 'accuracy', etc.).
            save_path: Optional path to save the figure.
            figsize: Figure size.
        
        Example:
            >>> results = {
            ...     'LSTM': {'mae': 0.1, 'rmse': 0.15},
            ...     'Direct Query': {'mae': 0.2, 'rmse': 0.25}
            ... }
            >>> plot_method_comparison(results, metric='mae')
        """
        methods = list(results.keys())
        values = [results[m].get(metric, 0) for m in methods]
        
        fig, ax = plt.subplots(figsize=figsize)
        
        bars = ax.bar(methods, values, color='steelblue', alpha=0.7, edgecolor='black')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}',
                   ha='center', va='bottom', fontsize=10)
        
        ax.set_ylabel(metric.upper(), fontsize=12)
        ax.set_title(f'Method Comparison: {metric.upper()}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150)
        
        plt.close()
    
    @staticmethod
    def plot_training_history(history: Dict[str, List[float]],
                             save_path: Optional[str] = None,
                             figsize: tuple = (10, 6)) -> None:
        """
        Plot training history (loss over epochs).
        
        Args:
            history: Dictionary with keys like 'train_loss', 'val_loss'.
            save_path: Optional path to save the figure.
            figsize: Figure size.
        
        Example:
            >>> plot_training_history({'train_loss': [...], 'val_loss': [...]})
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        for key, values in history.items():
            ax.plot(values, marker='o', label=key, linewidth=2, markersize=4)
        
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Training History', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150)
        
        plt.close()
    
    @staticmethod
    def plot_sequence_samples(sequences: np.ndarray,
                             labels: Optional[np.ndarray] = None,
                             n_samples: int = 5,
                             save_path: Optional[str] = None,
                             figsize: tuple = (12, 8)) -> None:
        """
        Plot sample sequences from dataset.
        
        Args:
            sequences: Array of sequences.
            labels: Optional class labels.
            n_samples: Number of samples to plot.
            save_path: Optional path to save the figure.
            figsize: Figure size.
        
        Example:
            >>> plot_sequence_samples(X_test, y_test, n_samples=5)
        """
        n_samples = min(n_samples, len(sequences))
        n_cols = min(3, n_samples)
        n_rows = (n_samples + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        if n_rows == 1 and n_cols == 1:
            axes = [[axes]]
        elif n_rows == 1 or n_cols == 1:
            axes = axes.reshape(n_rows, n_cols)
        
        for idx in range(n_samples):
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row, col]
            
            ax.plot(sequences[idx], marker='o', linewidth=2, markersize=4)
            
            title = f'Sample {idx}'
            if labels is not None:
                title += f' (Class {labels[idx]})'
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(n_samples, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150)
        
        plt.close()


def plot_results(y_true: np.ndarray,
                y_pred: np.ndarray,
                task: str,
                method_name: str = "Method",
                save_path: Optional[str] = None) -> None:
    """
    Convenience function to plot results based on task type.
    
    Args:
        y_true: True values or labels.
        y_pred: Predicted values or labels.
        task: Task type ('forecasting' or 'classification').
        method_name: Name of the method.
        save_path: Optional path to save.
    
    Example:
        >>> plot_results(y_test, predictions, task='forecasting', method_name='LSTM')
    """
    if task == 'forecasting':
        TimeSeriesPlotter.plot_forecasting_results(y_true, y_pred, method_name, save_path)
    elif task == 'classification':
        TimeSeriesPlotter.plot_confusion_matrix(y_true, y_pred, method_name, save_path)
    else:
        raise ValueError(f"Unknown task: {task}")
