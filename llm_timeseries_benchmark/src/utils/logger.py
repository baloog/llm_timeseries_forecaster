"""
Logging utilities for the LLM timeseries benchmark project.

This module provides structured logging functionality for all experiments.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from .helpers import get_output_dir


class StructuredLogger:
    """
    A structured logger that outputs to both console and file.
    
    This logger provides a unified interface for logging throughout the project,
    with support for different log levels and automatic file output.
    """
    
    _instance: Optional['StructuredLogger'] = None
    
    def __init__(self, name: str = "llm_timeseries_benchmark", 
                 log_file: Optional[str] = None, 
                 level: int = logging.INFO):
        """
        Initialize the logger.
        
        Args:
            name: Logger name. Defaults to "llm_timeseries_benchmark".
            log_file: Optional log file path. If None, logs are written to logs/ directory.
            level: Logging level. Defaults to logging.INFO.
        
        Example:
            >>> logger = StructuredLogger("my_experiment")
            >>> logger.info("Training started")
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        
        # Remove any existing handlers to avoid duplicates
        self.logger.handlers = []
        
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # File handler
        if log_file is None:
            logs_dir = get_output_dir('logs')
            log_file = logs_dir / f"{name}.log"
        else:
            log_file = Path(log_file)
        
        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
        
        self.logger.info(f"Logger initialized for {name}")
    
    def info(self, message: str) -> None:
        """Log an info level message."""
        self.logger.info(message)
    
    def debug(self, message: str) -> None:
        """Log a debug level message."""
        self.logger.debug(message)
    
    def warning(self, message: str) -> None:
        """Log a warning level message."""
        self.logger.warning(message)
    
    def error(self, message: str) -> None:
        """Log an error level message."""
        self.logger.error(message)
    
    def critical(self, message: str) -> None:
        """Log a critical level message."""
        self.logger.critical(message)
    
    @classmethod
    def get_logger(cls, name: str = "llm_timeseries_benchmark") -> 'StructuredLogger':
        """
        Get or create a singleton instance of the logger.
        
        Args:
            name: Logger name.
        
        Returns:
            StructuredLogger: Singleton logger instance.
        
        Example:
            >>> logger = StructuredLogger.get_logger("my_experiment")
            >>> logger.info("This is a test")
        """
        if cls._instance is None:
            cls._instance = cls(name=name)
        return cls._instance


# Convenience function to get logger
def get_logger(name: str = "llm_timeseries_benchmark") -> StructuredLogger:
    """
    Get the global logger instance.
    
    Args:
        name: Logger name.
    
    Returns:
        StructuredLogger: Logger instance.
    
    Example:
        >>> logger = get_logger()
        >>> logger.info("Test message")
    """
    return StructuredLogger.get_logger(name)
