"""
Evaluation metrics for the LLM timeseries benchmark project.

This module provides metrics for both forecasting and classification tasks:
- Forecasting: MAE, RMSE, MSE
- Classification: Accuracy, Precision, Recall, F1
"""

import numpy as np
from typing import Dict, Tuple
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix


class ForecastingMetrics:
    """
    Metrics for time series forecasting tasks.
    """
    
    @staticmethod
    def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Mean Absolute Error (MAE).
        
        MAE = (1/n) * Σ|y_true - y_pred|
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
        
        Returns:
            float: MAE score.
        
        Example:
            >>> mae = ForecastingMetrics.mean_absolute_error(y_true, y_pred)
        """
        y_true = np.asarray(y_true, dtype=np.float32).flatten()
        y_pred = np.asarray(y_pred, dtype=np.float32).flatten()
        return np.mean(np.abs(y_true - y_pred))
    
    @staticmethod
    def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Root Mean Squared Error (RMSE).
        
        RMSE = sqrt((1/n) * Σ(y_true - y_pred)²)
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
        
        Returns:
            float: RMSE score.
        
        Example:
            >>> rmse = ForecastingMetrics.root_mean_squared_error(y_true, y_pred)
        """
        y_true = np.asarray(y_true, dtype=np.float32).flatten()
        y_pred = np.asarray(y_pred, dtype=np.float32).flatten()
        return np.sqrt(np.mean((y_true - y_pred) ** 2))
    
    @staticmethod
    def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Mean Squared Error (MSE).
        
        MSE = (1/n) * Σ(y_true - y_pred)²
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
        
        Returns:
            float: MSE score.
        
        Example:
            >>> mse = ForecastingMetrics.mean_squared_error(y_true, y_pred)
        """
        y_true = np.asarray(y_true, dtype=np.float32).flatten()
        y_pred = np.asarray(y_pred, dtype=np.float32).flatten()
        return np.mean((y_true - y_pred) ** 2)
    
    @staticmethod
    def mean_absolute_percentage_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Mean Absolute Percentage Error (MAPE).
        
        MAPE = (1/n) * Σ|y_true - y_pred| / |y_true|
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
        
        Returns:
            float: MAPE score (as percentage).
        """
        y_true = np.asarray(y_true, dtype=np.float32).flatten()
        y_pred = np.asarray(y_pred, dtype=np.float32).flatten()
        
        # Avoid division by zero
        mask = y_true != 0
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    @staticmethod
    def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Compute all forecasting metrics.
        
        Args:
            y_true: True values.
            y_pred: Predicted values.
        
        Returns:
            Dict: Dictionary with all metric values.
        
        Example:
            >>> metrics = ForecastingMetrics.compute_all_metrics(y_true, y_pred)
            >>> print(metrics)
            # {'mae': 0.234, 'rmse': 0.345, 'mse': 0.119}
        """
        return {
            'mae': ForecastingMetrics.mean_absolute_error(y_true, y_pred),
            'rmse': ForecastingMetrics.root_mean_squared_error(y_true, y_pred),
            'mse': ForecastingMetrics.mean_squared_error(y_true, y_pred),
            'mape': ForecastingMetrics.mean_absolute_percentage_error(y_true, y_pred)
        }


class ClassificationMetrics:
    """
    Metrics for time series classification tasks.
    """
    
    @staticmethod
    def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate accuracy.
        
        Accuracy = (# correct predictions) / (# total predictions)
        
        Args:
            y_true: True class labels.
            y_pred: Predicted class labels.
        
        Returns:
            float: Accuracy score (0-1).
        
        Example:
            >>> acc = ClassificationMetrics.accuracy(y_true, y_pred)
        """
        y_true = np.asarray(y_true, dtype=np.int64).flatten()
        y_pred = np.asarray(y_pred, dtype=np.int64).flatten()
        return accuracy_score(y_true, y_pred)
    
    @staticmethod
    def precision(y_true: np.ndarray, y_pred: np.ndarray, average: str = 'weighted') -> float:
        """
        Calculate precision.
        
        Precision = TP / (TP + FP)
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            average: Averaging method ('weighted', 'macro', 'micro', 'binary'). Defaults to 'weighted'.
        
        Returns:
            float: Precision score.
        
        Example:
            >>> prec = ClassificationMetrics.precision(y_true, y_pred)
        """
        y_true = np.asarray(y_true, dtype=np.int64).flatten()
        y_pred = np.asarray(y_pred, dtype=np.int64).flatten()
        return precision_score(y_true, y_pred, average=average, zero_division=0)
    
    @staticmethod
    def recall(y_true: np.ndarray, y_pred: np.ndarray, average: str = 'weighted') -> float:
        """
        Calculate recall.
        
        Recall = TP / (TP + FN)
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            average: Averaging method. Defaults to 'weighted'.
        
        Returns:
            float: Recall score.
        
        Example:
            >>> rec = ClassificationMetrics.recall(y_true, y_pred)
        """
        y_true = np.asarray(y_true, dtype=np.int64).flatten()
        y_pred = np.asarray(y_pred, dtype=np.int64).flatten()
        return recall_score(y_true, y_pred, average=average, zero_division=0)
    
    @staticmethod
    def f1(y_true: np.ndarray, y_pred: np.ndarray, average: str = 'weighted') -> float:
        """
        Calculate F1 score.
        
        F1 = 2 * (Precision * Recall) / (Precision + Recall)
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            average: Averaging method. Defaults to 'weighted'.
        
        Returns:
            float: F1 score.
        
        Example:
            >>> f1 = ClassificationMetrics.f1(y_true, y_pred)
        """
        y_true = np.asarray(y_true, dtype=np.int64).flatten()
        y_pred = np.asarray(y_pred, dtype=np.int64).flatten()
        return f1_score(y_true, y_pred, average=average, zero_division=0)
    
    @staticmethod
    def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """
        Calculate confusion matrix.
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
        
        Returns:
            np.ndarray: Confusion matrix.
        
        Example:
            >>> cm = ClassificationMetrics.confusion_matrix(y_true, y_pred)
        """
        y_true = np.asarray(y_true, dtype=np.int64).flatten()
        y_pred = np.asarray(y_pred, dtype=np.int64).flatten()
        return confusion_matrix(y_true, y_pred)
    
    @staticmethod
    def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Compute all classification metrics.
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
        
        Returns:
            Dict: Dictionary with all metric values.
        
        Example:
            >>> metrics = ClassificationMetrics.compute_all_metrics(y_true, y_pred)
            >>> print(metrics)
            # {'accuracy': 0.92, 'precision': 0.91, 'recall': 0.92, 'f1': 0.91}
        """
        return {
            'accuracy': ClassificationMetrics.accuracy(y_true, y_pred),
            'precision': ClassificationMetrics.precision(y_true, y_pred),
            'recall': ClassificationMetrics.recall(y_true, y_pred),
            'f1': ClassificationMetrics.f1(y_true, y_pred)
        }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, task: str = 'forecasting') -> Dict[str, float]:
    """
    Compute metrics based on task type.
    
    Convenience function that selects appropriate metrics based on task.
    
    Args:
        y_true: True values or labels.
        y_pred: Predicted values or labels.
        task: Task type ('forecasting' or 'classification').
    
    Returns:
        Dict: Computed metrics.
    
    Example:
        >>> metrics = compute_metrics(y_true, y_pred, task='forecasting')
    """
    if task == 'forecasting':
        return ForecastingMetrics.compute_all_metrics(y_true, y_pred)
    elif task == 'classification':
        return ClassificationMetrics.compute_all_metrics(y_true, y_pred)
    else:
        raise ValueError(f"Unknown task: {task}")
