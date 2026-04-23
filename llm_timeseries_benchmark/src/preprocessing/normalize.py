"""
Data normalization utilities for the LLM timeseries benchmark project.

This module provides methods for normalizing time series data, supporting
both min-max and z-score normalization approaches.
"""

import numpy as np
from typing import Tuple, Optional


class Normalizer:
    """
    Handles data normalization with support for multiple methods.
    
    This class provides utilities to normalize and denormalize data using
    either min-max scaling or z-score (standardization) approaches.
    """
    
    def __init__(self, method: str = 'minmax'):
        """
        Initialize the normalizer.
        
        Args:
            method: Normalization method. Options are 'minmax' or 'zscore'.
                   Defaults to 'minmax'.
        
        Raises:
            ValueError: If method is not 'minmax' or 'zscore'.
        
        Example:
            >>> normalizer = Normalizer(method='minmax')
            >>> normalized = normalizer.normalize(data)
        """
        if method not in ['minmax', 'zscore']:
            raise ValueError(f"Method must be 'minmax' or 'zscore', got {method}")
        
        self.method = method
        self.min_val = None
        self.max_val = None
        self.mean_val = None
        self.std_val = None
    
    def fit(self, data: np.ndarray) -> 'Normalizer':
        """
        Fit the normalizer on the training data.
        
        Computes normalization parameters (min, max, mean, std) from the data.
        
        Args:
            data: Input data array (should be 1D or 2D).
        
        Returns:
            Normalizer: Self for method chaining.
        
        Example:
            >>> normalizer = Normalizer()
            >>> normalizer.fit(training_data)
        """
        data = np.asarray(data, dtype=np.float32)
        
        if self.method == 'minmax':
            self.min_val = np.min(data)
            self.max_val = np.max(data)
        elif self.method == 'zscore':
            self.mean_val = np.mean(data)
            self.std_val = np.std(data)
        
        return self
    
    def normalize(self, data: np.ndarray) -> np.ndarray:
        """
        Normalize the data.
        
        Args:
            data: Input data to normalize.
        
        Returns:
            np.ndarray: Normalized data.
        
        Raises:
            RuntimeError: If normalizer has not been fitted yet.
        
        Example:
            >>> normalizer.fit(train_data)
            >>> normalized = normalizer.normalize(test_data)
        """
        data = np.asarray(data, dtype=np.float32)
        
        if self.method == 'minmax':
            if self.min_val is None or self.max_val is None:
                raise RuntimeError("Normalizer not fitted. Call fit() first.")
            
            # Avoid division by zero
            if self.max_val == self.min_val:
                return np.zeros_like(data)
            
            return (data - self.min_val) / (self.max_val - self.min_val)
        
        elif self.method == 'zscore':
            if self.mean_val is None or self.std_val is None:
                raise RuntimeError("Normalizer not fitted. Call fit() first.")
            
            # Avoid division by zero
            if self.std_val == 0:
                return data - self.mean_val
            
            return (data - self.mean_val) / self.std_val
    
    def denormalize(self, data: np.ndarray) -> np.ndarray:
        """
        Denormalize the data back to original scale.
        
        Args:
            data: Normalized data to denormalize.
        
        Returns:
            np.ndarray: Denormalized data in original scale.
        
        Raises:
            RuntimeError: If normalizer has not been fitted yet.
        
        Example:
            >>> denormalized = normalizer.denormalize(normalized_data)
        """
        data = np.asarray(data, dtype=np.float32)
        
        if self.method == 'minmax':
            if self.min_val is None or self.max_val is None:
                raise RuntimeError("Normalizer not fitted. Call fit() first.")
            
            return data * (self.max_val - self.min_val) + self.min_val
        
        elif self.method == 'zscore':
            if self.mean_val is None or self.std_val is None:
                raise RuntimeError("Normalizer not fitted. Call fit() first.")
            
            return data * self.std_val + self.mean_val


def normalize_data(data: np.ndarray, method: str = 'minmax') -> Tuple[np.ndarray, Normalizer]:
    """
    Normalize data and return normalizer for later denormalization.
    
    This is a convenience function that fits a normalizer and immediately normalizes data.
    
    Args:
        data: Input data to normalize.
        method: Normalization method ('minmax' or 'zscore').
    
    Returns:
        Tuple: (normalized_data, normalizer) for later denormalization.
    
    Example:
        >>> normalized, normalizer = normalize_data(data)
        >>> denormalized = normalizer.denormalize(normalized)
    """
    normalizer = Normalizer(method=method)
    normalizer.fit(data)
    normalized = normalizer.normalize(data)
    return normalized, normalizer
