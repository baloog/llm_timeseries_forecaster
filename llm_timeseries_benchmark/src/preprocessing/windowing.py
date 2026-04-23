"""
Windowing utilities for creating supervised learning problems from time series.

This module provides functions to create sliding windows from time series data,
converting continuous sequences into input-output pairs suitable for model training.
"""

import numpy as np
from typing import Tuple, List


def create_sliding_windows(data: np.ndarray, 
                          input_length: int, 
                          output_length: int = 1,
                          step: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sliding windows from time series data.
    
    Converts a 1D time series into a supervised learning problem by creating
    sliding windows of input sequences paired with target outputs.
    
    Args:
        data: Input 1D time series data.
        input_length: Length of input window (number of time steps to look back).
        output_length: Length of output window (number of steps to predict ahead).
                      Defaults to 1 (single-step prediction).
        step: Step size for sliding window. Defaults to 1 (non-overlapping).
    
    Returns:
        Tuple: (X, y) where
            - X: Input sequences of shape (n_samples, input_length)
            - y: Target values of shape (n_samples, output_length)
    
    Raises:
        ValueError: If input_length or output_length is invalid.
    
    Example:
        >>> data = np.arange(100)  # 100 time steps
        >>> X, y = create_sliding_windows(data, input_length=10, output_length=1)
        >>> print(X.shape, y.shape)  # (90, 10) (90, 1)
    """
    data = np.asarray(data, dtype=np.float32).flatten()
    
    if input_length < 1 or output_length < 1:
        raise ValueError("input_length and output_length must be >= 1")
    
    if len(data) < input_length + output_length:
        raise ValueError(
            f"Data length ({len(data)}) must be >= input_length ({input_length}) + "
            f"output_length ({output_length})"
        )
    
    X = []
    y = []
    
    # Generate windows
    for i in range(0, len(data) - input_length - output_length + 1, step):
        # Input: from i to i + input_length
        X.append(data[i:i + input_length])
        # Output: from i + input_length to i + input_length + output_length
        y.append(data[i + input_length:i + input_length + output_length])
    
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    
    return X, y


def create_classification_windows(data: np.ndarray, 
                                 labels: np.ndarray,
                                 window_length: int,
                                 step: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sliding windows for classification tasks.
    
    Converts time series with class labels into windowed samples where each window
    is labeled with the class of its center point (or first point).
    
    Args:
        data: Input 2D array of shape (n_samples, n_features) or 1D time series.
        labels: Class labels corresponding to each time point or sample.
        window_length: Length of the window.
        step: Step size for sliding window. Defaults to 1.
    
    Returns:
        Tuple: (X_windowed, y_windowed) where
            - X_windowed: Windowed samples of shape (n_windows, window_length, n_features)
            - y_windowed: Labels for each window
    
    Example:
        >>> data = np.random.randn(100, 5)  # 100 samples, 5 features
        >>> labels = np.random.randint(0, 3, 100)  # 3 classes
        >>> X, y = create_classification_windows(data, labels, window_length=10)
    """
    data = np.asarray(data, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64).flatten()
    
    if len(data) != len(labels):
        raise ValueError("data and labels must have the same length")
    
    if window_length < 1:
        raise ValueError("window_length must be >= 1")
    
    # If each row is already a labeled sequence, keep it simple and slice to the
    # requested length instead of creating windows across samples.
    if data.ndim == 2:
        if data.shape[1] < window_length:
            raise ValueError(
                f"Sequence length ({data.shape[1]}) must be >= window_length ({window_length})"
            )
        return data[:, :window_length].astype(np.float32), labels.astype(np.int64)

    if len(data) < window_length:
        raise ValueError(f"Data length ({len(data)}) must be >= window_length ({window_length})")
    
    X_windows = []
    y_windows = []
    
    for i in range(0, len(data) - window_length + 1, step):
        X_windows.append(data[i:i + window_length])
        # Use the label of the first element in the window
        y_windows.append(labels[i])
    
    X_windows = np.array(X_windows, dtype=np.float32)
    y_windows = np.array(y_windows, dtype=np.int64)
    
    return X_windows, y_windows


def train_test_split_windows(X: np.ndarray, 
                             y: np.ndarray, 
                             train_ratio: float = 0.8) -> Tuple[np.ndarray, np.ndarray, 
                                                                  np.ndarray, np.ndarray]:
    """
    Split windowed data into training and testing sets.
    
    For time series, we typically split chronologically to avoid data leakage
    rather than random shuffling.
    
    Args:
        X: Input sequences.
        y: Target values.
        train_ratio: Proportion of data for training. Defaults to 0.8.
    
    Returns:
        Tuple: (X_train, X_test, y_train, y_test)
    
    Example:
        >>> X_train, X_test, y_train, y_test = train_test_split_windows(X, y, train_ratio=0.8)
    """
    if not (0 < train_ratio < 1):
        raise ValueError("train_ratio must be between 0 and 1")
    
    n_samples = len(X)
    split_idx = int(n_samples * train_ratio)
    
    X_train = X[:split_idx]
    X_test = X[split_idx:]
    y_train = y[:split_idx]
    y_test = y[split_idx:]
    
    return X_train, X_test, y_train, y_test
