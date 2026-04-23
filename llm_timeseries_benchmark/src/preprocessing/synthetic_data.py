"""
Synthetic data generation for the LLM timeseries benchmark project.

This module generates synthetic time series data for both forecasting and
classification tasks, enabling offline experimentation without external APIs.
"""

import numpy as np
from pathlib import Path
from typing import Tuple
import os


def generate_forecasting_data(n_samples: int = 1000, 
                            noise_level: float = 0.1,
                            seed: int = 42) -> np.ndarray:
    """
    Generate synthetic time series data for forecasting tasks.
    
    Creates a realistic time series with multiple components:
    - Slow trend component (long-term direction)
    - Multiple sinusoidal seasonalities (short and long cycles)
    - Moderate Gaussian noise
    - Slight local variations and momentum
    
    This creates a learnable but non-trivial forecasting challenge.
    
    Args:
        n_samples: Number of time steps to generate.
        noise_level: Standard deviation of Gaussian noise. Defaults to 0.1.
        seed: Random seed for reproducibility.
    
    Returns:
        np.ndarray: Generated time series of shape (n_samples,).
    
    Example:
        >>> data = generate_forecasting_data(n_samples=1000)
        >>> print(data.shape)  # (1000,)
    """
    np.random.seed(seed)
    
    t = np.arange(n_samples, dtype=np.float32)
    
    # 1. Slow trend component (realistic long-term direction)
    # Using a polynomial trend for smoothness
    trend = 0.003 * t + 0.0001 * t**1.5 / 1000.0
    
    # 2. Primary seasonality: strong cycle (period ~60 steps)
    seasonality_1 = 2.0 * np.sin(2 * np.pi * t / 60)
    
    # 3. Secondary seasonality: weaker, faster cycle (period ~20 steps)
    seasonality_2 = 1.0 * np.sin(2 * np.pi * t / 20 + np.pi / 3)
    
    # 4. Tertiary seasonality: even weaker cycle (period ~200 steps)
    seasonality_3 = 0.5 * np.sin(2 * np.pi * t / 200 + np.pi / 6)
    
    # 5. Local momentum/autocorrelation effect
    # (simulates persistence in real-world time series)
    momentum = np.zeros(n_samples)
    momentum[0] = 0
    for i in range(1, n_samples):
        momentum[i] = 0.4 * momentum[i - 1] + np.random.randn() * 0.2
    
    # 6. Noise: moderate level for realism
    noise = noise_level * np.random.randn(n_samples)
    
    # Combine all components
    data = trend + seasonality_1 + seasonality_2 + seasonality_3 + momentum + noise
    
    return data.astype(np.float32)


def generate_classification_data(n_samples: int = 500, 
                                sequence_length: int = 50,
                                n_classes: int = 3,
                                noise_level: float = 0.05,
                                seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic time series data for classification tasks.
    
    Creates 3 classes with distinct, meaningful waveform patterns:
    - Class 0: Smooth sinusoidal waves (like price oscillations)
    - Class 1: Pulse-like or square-like waves with smoothing (like step changes)
    - Class 2: Sawtooth or triangular-like waves (like ramps or trends)
    
    Each class has variations in:
    - Amplitude (scaled by random factor 0.7-1.3)
    - Phase (random shift to avoid trivial classification)
    - Trend (small upward/downward bias 0.1-0.3 per step)
    - Noise (controlled Gaussian noise)
    
    This creates patterns that are distinguishable but not trivially easy.
    
    Args:
        n_samples: Total number of sequences to generate.
        sequence_length: Length of each sequence.
        n_classes: Number of classes. Defaults to 3.
        noise_level: Standard deviation of Gaussian noise. Defaults to 0.05.
        seed: Random seed for reproducibility.
    
    Returns:
        Tuple: (data, labels) where
            - data: Shape (n_samples, sequence_length)
            - labels: Shape (n_samples,) with class indices
    
    Example:
        >>> data, labels = generate_classification_data(n_samples=500, n_classes=3)
        >>> print(data.shape, labels.shape)  # (500, 50) (500,)
    """
    np.random.seed(seed)
    
    if n_classes < 2:
        raise ValueError("n_classes must be >= 2")
    
    data = []
    labels = []
    
    # Generate samples per class
    samples_per_class = n_samples // n_classes
    
    for class_idx in range(n_classes):
        for sample_num in range(samples_per_class):
            t = np.arange(sequence_length) / sequence_length
            
            # Random amplitude scaling (0.7 to 1.3)
            amplitude_scale = np.random.uniform(0.7, 1.3)
            
            # Random phase shift (0 to 2π)
            phase_shift = np.random.uniform(0, 2 * np.pi)
            
            # Random trend component (small upward/downward bias)
            trend_slope = np.random.uniform(-0.2, 0.3)
            trend = trend_slope * t
            
            if class_idx == 0:
                # Class 0: Smooth sinusoidal wave
                # Represents smooth oscillatory behavior
                base_pattern = amplitude_scale * np.sin(2 * np.pi * t + phase_shift)
                pattern = base_pattern + trend
                
            elif class_idx == 1:
                # Class 1: Pulse-like or square-like wave with smoothing
                # Represents step changes with some smoothing (not sharp transitions)
                raw_square = np.sign(np.sin(2 * np.pi * t + phase_shift))
                # Smooth it using a moving average effect
                base_pattern = amplitude_scale * raw_square
                # Add a smooth transition layer to reduce artificiality
                smooth_component = 0.3 * np.sin(4 * np.pi * t + phase_shift)
                pattern = base_pattern + smooth_component + trend
                
            else:  # class_idx == 2
                # Class 2: Sawtooth or triangular-like wave
                # Represents ramp-like or sawtooth behavior
                base_pattern = amplitude_scale * (2 * (t - np.floor(t + 0.5)))
                # Add slight oscillation to make it less artificial
                oscillation = 0.2 * np.sin(4 * np.pi * t + phase_shift)
                pattern = base_pattern + oscillation + trend
            
            # Add noise
            sequence = pattern + noise_level * np.random.randn(sequence_length)
            
            # Clip to reasonable range to maintain pattern recognizability
            sequence = np.clip(sequence, -3.0, 3.0)
            
            data.append(sequence)
            labels.append(class_idx)
    
    # Handle remainder samples
    remainder = n_samples % n_classes
    for sample_num in range(remainder):
        class_idx = sample_num % n_classes
        t = np.arange(sequence_length) / sequence_length
        
        amplitude_scale = np.random.uniform(0.7, 1.3)
        phase_shift = np.random.uniform(0, 2 * np.pi)
        trend_slope = np.random.uniform(-0.2, 0.3)
        trend = trend_slope * t
        
        if class_idx == 0:
            base_pattern = amplitude_scale * np.sin(2 * np.pi * t + phase_shift)
            pattern = base_pattern + trend
        elif class_idx == 1:
            raw_square = np.sign(np.sin(2 * np.pi * t + phase_shift))
            base_pattern = amplitude_scale * raw_square
            smooth_component = 0.3 * np.sin(4 * np.pi * t + phase_shift)
            pattern = base_pattern + smooth_component + trend
        else:
            base_pattern = amplitude_scale * (2 * (t - np.floor(t + 0.5)))
            oscillation = 0.2 * np.sin(4 * np.pi * t + phase_shift)
            pattern = base_pattern + oscillation + trend
        
        sequence = pattern + noise_level * np.random.randn(sequence_length)
        sequence = np.clip(sequence, -3.0, 3.0)
        
        data.append(sequence)
        labels.append(class_idx)
    
    data = np.array(data, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)
    
    # Shuffle data and labels together
    shuffle_idx = np.random.permutation(len(data))
    data = data[shuffle_idx]
    labels = labels[shuffle_idx]
    
    return data, labels


def save_data(data: np.ndarray, 
              labels: np.ndarray = None,
              task_name: str = "forecasting",
              output_dir: str = None) -> Tuple[str, str]:
    """
    Save generated data to disk in numpy format.
    
    Args:
        data: Data array to save.
        labels: Optional labels array (for classification tasks).
        task_name: Name of the task ('forecasting' or 'classification').
        output_dir: Output directory. If None, uses data/processed/ relative to project root.
    
    Returns:
        Tuple: (data_path, labels_path) file paths where data was saved.
    
    Example:
        >>> data = generate_forecasting_data()
        >>> data_path, _ = save_data(data, task_name='forecasting')
    """
    if output_dir is None:
        # Use relative path from project root
        project_root = Path(__file__).parent.parent.parent
        output_dir = project_root / 'data' / 'processed'
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save data
    data_path = output_dir / f"{task_name}_data.npy"
    np.save(data_path, data)
    
    # Save labels if provided
    labels_path = None
    if labels is not None:
        labels_path = output_dir / f"{task_name}_labels.npy"
        np.save(labels_path, labels)
    
    return str(data_path), str(labels_path) if labels_path else None


def load_data(task_name: str = "forecasting", 
              data_dir: str = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load previously saved data from disk.
    
    Args:
        task_name: Name of the task ('forecasting' or 'classification').
        data_dir: Data directory. If None, uses data/processed/ relative to project root.
    
    Returns:
        Tuple: (data, labels) where labels is None for forecasting tasks.
    
    Raises:
        FileNotFoundError: If data file doesn't exist.
    
    Example:
        >>> data, labels = load_data(task_name='classification')
    """
    if data_dir is None:
        project_root = Path(__file__).parent.parent.parent
        data_dir = project_root / 'data' / 'processed'
    
    data_dir = Path(data_dir)
    
    # Load data
    data_path = data_dir / f"{task_name}_data.npy"
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    
    data = np.load(data_path)
    
    # Load labels if they exist
    labels_path = data_dir / f"{task_name}_labels.npy"
    labels = np.load(labels_path) if labels_path.exists() else None
    
    return data, labels


def generate_and_save_demo_data(output_dir: str = None) -> None:
    """
    Generate and save demo datasets for both tasks.
    
    Creates synthetic data for forecasting and classification tasks,
    saving them to the processed data directory.
    
    Args:
        output_dir: Output directory. If None, uses data/processed/.
    
    Example:
        >>> generate_and_save_demo_data()
        >>> # Now data files are ready in data/processed/
    """
    if output_dir is None:
        project_root = Path(__file__).parent.parent.parent
        output_dir = project_root / 'data' / 'processed'
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate forecasting data
    print("Generating forecasting data...")
    forecasting_data = generate_forecasting_data(n_samples=1000, noise_level=0.1)
    save_data(forecasting_data, task_name='forecasting', output_dir=output_dir)
    print(f"Saved forecasting data to {output_dir}")
    
    # Generate classification data
    print("Generating classification data...")
    classification_data, classification_labels = generate_classification_data(
        n_samples=500,
        sequence_length=50,
        n_classes=3
    )
    save_data(classification_data, classification_labels, 
              task_name='classification', output_dir=output_dir)
    print(f"Saved classification data to {output_dir}")
