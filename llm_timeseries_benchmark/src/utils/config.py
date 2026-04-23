"""
Configuration management for the LLM timeseries benchmark project.

This module handles loading, parsing, and accessing configuration files in YAML format.
"""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from .helpers import get_config_dir


class Config:
    """
    Configuration management class that loads YAML configuration files.
    
    This class provides convenient access to configuration parameters, with support
    for nested keys and default values.
    """
    
    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        """
        Initialize the configuration.
        
        Args:
            config_dict: Dictionary containing configuration. If None, empty config is used.
        
        Example:
            >>> config = Config({'task': 'forecasting', 'method': 'lstm'})
            >>> task = config.get('task')
        """
        self.config = config_dict if config_dict is not None else {}
    
    @staticmethod
    def load_from_file(config_file: str) -> 'Config':
        """
        Load configuration from a YAML file.
        
        Args:
            config_file: Path to the YAML configuration file.
        
        Returns:
            Config: Loaded configuration object.
        
        Raises:
            FileNotFoundError: If the configuration file doesn't exist.
            yaml.YAMLError: If the YAML file is malformed.
        
        Example:
            >>> config = Config.load_from_file('configs/forecasting.yaml')
            >>> print(config.get('task'))
        """
        config_path = Path(config_file)
        
        # If relative path, assume it's in the config directory
        if not config_path.is_absolute():
            config_path = get_config_dir() / config_file
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        return Config(config_dict or {})
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a configuration value by key.
        
        Supports nested keys using dot notation (e.g., 'model.layers').
        
        Args:
            key: Configuration key (supports dot notation for nested keys).
            default: Default value if key is not found.
        
        Returns:
            Any: Configuration value or default.
        
        Example:
            >>> config = Config({'task': 'forecasting'})
            >>> task = config.get('task')
            >>> missing = config.get('nonexistent', 'default_value')
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any) -> None:
        """
        Set a configuration value.
        
        Supports nested keys using dot notation.
        
        Args:
            key: Configuration key (supports dot notation for nested keys).
            value: Value to set.
        
        Example:
            >>> config = Config()
            >>> config.set('task', 'forecasting')
            >>> config.set('model.layers', 2)
        """
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def get_dict(self) -> Dict[str, Any]:
        """
        Get the entire configuration as a dictionary.
        
        Returns:
            Dict: Configuration dictionary.
        """
        return self.config
    
    def __repr__(self) -> str:
        """String representation of configuration."""
        return f"Config({self.config})"
    
    def __str__(self) -> str:
        """Human-readable string representation."""
        import json
        return json.dumps(self.config, indent=2)


def load_config(config_name: str) -> Config:
    """
    Convenience function to load a configuration file.
    
    Args:
        config_name: Name of the config file (e.g., 'forecasting', 'classification').
    
    Returns:
        Config: Loaded configuration object.
    
    Example:
        >>> config = load_config('forecasting')
    """
    return Config.load_from_file(f"{config_name}.yaml")
