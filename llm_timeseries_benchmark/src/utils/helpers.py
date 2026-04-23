"""
Utility helper functions for the LLM timeseries benchmark project.

This module contains general-purpose helper functions used across the project.
"""

import os
from pathlib import Path
from typing import Union


def get_project_root() -> Path:
    """
    Get the root directory of the project.
    
    Returns:
        Path: Absolute path to the project root directory.
    
    Example:
        >>> root = get_project_root()
        >>> print(root)
    """
    return Path(__file__).parent.parent.parent


def ensure_dir_exists(path: Union[str, Path]) -> Path:
    """
    Ensure that a directory exists, creating it if necessary.
    
    Args:
        path: Path to the directory (can be string or Path object).
    
    Returns:
        Path: The directory path as a Path object.
    
    Example:
        >>> output_dir = ensure_dir_exists('outputs/plots')
        >>> print(output_dir)
    """
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def get_data_dir(subdir: str = "") -> Path:
    """
    Get the data directory path, optionally with subdirectory.
    
    Args:
        subdir: Optional subdirectory name (e.g., 'processed', 'raw', 'splits').
    
    Returns:
        Path: Path to the data directory (or subdirectory if specified).
    
    Example:
        >>> processed_dir = get_data_dir('processed')
        >>> raw_dir = get_data_dir('raw')
    """
    root = get_project_root()
    data_dir = root / 'data' / subdir
    return ensure_dir_exists(data_dir)


def get_output_dir(subdir: str = "") -> Path:
    """
    Get the output directory path, optionally with subdirectory.
    
    Args:
        subdir: Optional subdirectory name (e.g., 'plots', 'logs', 'tables', 'checkpoints').
    
    Returns:
        Path: Path to the output directory (or subdirectory if specified).
    
    Example:
        >>> plots_dir = get_output_dir('plots')
        >>> logs_dir = get_output_dir('logs')
    """
    root = get_project_root()
    output_dir = root / 'outputs' / subdir
    return ensure_dir_exists(output_dir)


def get_config_dir() -> Path:
    """
    Get the config directory path.
    
    Returns:
        Path: Path to the configs directory.
    
    Example:
        >>> config_dir = get_config_dir()
    """
    root = get_project_root()
    return ensure_dir_exists(root / 'configs')


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """
    Safely divide two numbers, returning a default value if denominator is zero.
    
    Args:
        numerator: The numerator.
        denominator: The denominator.
        default: Default value to return if denominator is zero. Defaults to 0.0.
    
    Returns:
        float: Result of division or default value.
    
    Example:
        >>> result = safe_divide(10, 2)
        >>> print(result)  # 5.0
    """
    return numerator / denominator if denominator != 0 else default
