"""
Data loading utilities for the LLM timeseries benchmark project.

This module provides functions to load and prepare datasets for training and evaluation.
"""

import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from .windowing import create_sliding_windows, create_classification_windows, train_test_split_windows
from .normalize import normalize_data, Normalizer
from .synthetic_data import load_data, generate_and_save_demo_data


class DataLoader:
    """
    Unified data loader for both forecasting and classification tasks.
    
    This class handles loading, preprocessing, and splitting data, providing
    a clean interface for accessing train/test data in both tasks.
    """
    
    def __init__(self, task: str, data_dir: Optional[str] = None):
        """
        Initialize the data loader.
        
        Args:
            task: Task type ('forecasting' or 'classification').
            data_dir: Directory containing data files. If None, uses data/processed/.
        
        Raises:
            ValueError: If task is not recognized.
        
        Example:
            >>> loader = DataLoader(task='forecasting')
            >>> X_train, X_test, y_train, y_test = loader.load()
        """
        if task not in ['forecasting', 'classification']:
            raise ValueError(f"Task must be 'forecasting' or 'classification', got {task}")
        
        self.task = task
        
        if data_dir is None:
            project_root = Path(__file__).parent.parent.parent
            data_dir = project_root / 'data' / 'processed'
        
        self.data_dir = Path(data_dir)
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.normalizer = None
    
    def load(self, 
             input_length: int = 10,
             output_length: int = 1,
             train_ratio: float = 0.8,
             normalization: str = 'minmax',
             regenerate: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load and preprocess data.
        
        For forecasting tasks:
        - Creates sliding windows from the time series
        - Splits into train/test sets
        - Optionally normalizes data
        
        For classification tasks:
        - Loads windowed sequences and labels
        - Splits into train/test sets
        - Optionally normalizes each feature independently
        
        Args:
            input_length: Length of input window. Defaults to 10.
            output_length: Length of output window (forecasting only). Defaults to 1.
            train_ratio: Train/test split ratio. Defaults to 0.8.
            normalization: Normalization method ('minmax', 'zscore', or None). Defaults to 'minmax'.
            regenerate: If True, regenerate synthetic data even if it exists.
        
        Returns:
            Tuple: (X_train, X_test, y_train, y_test)
        
        Example:
            >>> loader = DataLoader(task='forecasting')
            >>> X_train, X_test, y_train, y_test = loader.load(input_length=10)
        """
        # Try to load data, regenerate if necessary
        try:
            data, labels = load_data(self.task, self.data_dir)
        except FileNotFoundError:
            print(f"Data not found in {self.data_dir}. Generating synthetic data...")
            generate_and_save_demo_data(self.data_dir)
            data, labels = load_data(self.task, self.data_dir)
        
        if self.task == 'forecasting':
            # Create sliding windows for forecasting
            X, y = create_sliding_windows(data, input_length, output_length)
        else:  # classification
            # Use pre-labeled windows
            X, y = create_classification_windows(data, labels, window_length=input_length)
        
        # Split into train and test
        X_train, X_test, y_train, y_test = train_test_split_windows(
            X, y, train_ratio=train_ratio
        )
        
        # Normalize data if requested
        if normalization:
            if self.task == 'forecasting':
                # Normalize on training set, apply to test set
                X_train_norm, self.normalizer = normalize_data(X_train, method=normalization)
                X_test_norm = self.normalizer.normalize(X_test)
                y_train_norm = self.normalizer.normalize(y_train)
                y_test_norm = self.normalizer.normalize(y_test)
                
                X_train = X_train_norm
                X_test = X_test_norm
                y_train = y_train_norm
                y_test = y_test_norm
            else:
                # For classification, normalize features independently
                # Reshape to (n_samples * seq_len, n_features) for fitting
                X_train_flat = X_train.reshape(-1)
                
                normalizer = Normalizer(method=normalization)
                normalizer.fit(X_train_flat)
                self.normalizer = normalizer
                
                X_train = normalizer.normalize(X_train)
                X_test = normalizer.normalize(X_test)

        # Keep dtypes and shapes predictable across all modules.
        X_train = np.asarray(X_train, dtype=np.float32)
        X_test = np.asarray(X_test, dtype=np.float32)

        if self.task == 'forecasting':
            y_train = np.asarray(y_train, dtype=np.float32).reshape(-1, output_length)
            y_test = np.asarray(y_test, dtype=np.float32).reshape(-1, output_length)
        else:
            y_train = np.asarray(y_train, dtype=np.int64).reshape(-1)
            y_test = np.asarray(y_test, dtype=np.int64).reshape(-1)
        
        # Store for reference
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        
        return X_train, X_test, y_train, y_test
    
    def get_split_info(self) -> dict:
        """
        Get information about the current data split.
        
        Returns:
            dict: Dictionary with split information.
        
        Example:
            >>> info = loader.get_split_info()
            >>> print(info['train_size'], info['test_size'])
        """
        if self.X_train is None:
            raise RuntimeError("Data not loaded. Call load() first.")
        
        return {
            'task': self.task,
            'train_size': len(self.X_train),
            'test_size': len(self.X_test),
            'input_shape': self.X_train.shape[1:],
            'output_shape': self.y_train.shape[1:],
            'normalization': self.normalizer.method if self.normalizer else None
        }


def load_forecasting_data(input_length: int = 10,
                         output_length: int = 1,
                         train_ratio: float = 0.8,
                         normalization: str = 'minmax') -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convenience function to load forecasting data.
    
    Args:
        input_length: Length of input window.
        output_length: Length of output window.
        train_ratio: Train/test split ratio.
        normalization: Normalization method.
    
    Returns:
        Tuple: (X_train, X_test, y_train, y_test)
    
    Example:
        >>> X_train, X_test, y_train, y_test = load_forecasting_data()
    """
    loader = DataLoader(task='forecasting')
    return loader.load(input_length, output_length, train_ratio, normalization)


def load_classification_data(window_length: int = 10,
                            train_ratio: float = 0.8,
                            normalization: str = 'minmax') -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Convenience function to load classification data.
    
    Args:
        window_length: Length of input window.
        train_ratio: Train/test split ratio.
        normalization: Normalization method.
    
    Returns:
        Tuple: (X_train, X_test, y_train, y_test)
    
    Example:
        >>> X_train, X_test, y_train, y_test = load_classification_data()
    """
    loader = DataLoader(task='classification')
    return loader.load(input_length=window_length, train_ratio=train_ratio, 
                      normalization=normalization)
