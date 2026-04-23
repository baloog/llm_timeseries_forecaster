"""
Convert NPY dataset files to CSV format for easy inspection and analysis.

Why convert from NPY to CSV?
- .npy files are binary format: efficient for storage and fast I/O in Python
- .csv files are human-readable: can be opened in Excel, text editors, etc.
- CSV enables quick data exploration without loading into Python

Reshaping Logic:
- .npy files may store timeseries data as 3D arrays: (samples, timesteps, features)
- CSV format requires 2D arrays: (samples, columns)
- Reshaping converts 3D to 2D by flattening: (timesteps * features) becomes a single row
- Example: 100 samples × 24 timesteps × 3 features → 100 samples × 72 columns

Features:
- Loads classification and forecasting datasets from data/processed/
- Combines features with labels when both exist
- Creates data/processed/csv/ directory automatically
- Generates clear column names (feature_0, feature_1, ..., target)
- Provides logging and data preview
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path


def setup_output_directory(output_dir):
    """Create output directory if it doesn't exist."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"✓ Output directory created/verified: {output_dir}")


def load_npy_file(file_path):
    """
    Load a .npy file and return the numpy array.
    
    Args:
        file_path (str): Path to the .npy file
        
    Returns:
        np.ndarray: Loaded array
    """
    if not os.path.exists(file_path):
        print(f"⚠ Warning: File not found: {file_path}")
        return None
    
    array = np.load(file_path)
    print(f"  Loaded: {os.path.basename(file_path)}")
    print(f"  Shape: {array.shape}")
    print(f"  Data type: {array.dtype}")
    return array


def reshape_3d_to_2d(data_3d):
    """
    Reshape multi-dimensional array to 2D for CSV export.
    
    If data is 3D (samples, timesteps, features), reshape to:
    2D (samples, timesteps * features)
    
    If data is already 2D, return as-is.
    
    If data is 1D, reshape to 2D (samples, 1) for CSV compatibility.
    
    Args:
        data_3d (np.ndarray): Input array, possibly 1D, 2D, or 3D
        
    Returns:
        np.ndarray: 2D array suitable for CSV export
    """
    if data_3d.ndim == 3:
        # Reshape from (samples, timesteps, features) to (samples, timesteps * features)
        samples, timesteps, features = data_3d.shape
        data_2d = data_3d.reshape(samples, timesteps * features)
        print(f"  Reshaped from {data_3d.shape} to {data_2d.shape}")
        return data_2d
    elif data_3d.ndim == 2:
        print(f"  Data is already 2D: {data_3d.shape}")
        return data_3d
    elif data_3d.ndim == 1:
        # Reshape from (samples,) to (samples, 1)
        data_2d = data_3d.reshape(-1, 1)
        print(f"  Reshaped from {data_3d.shape} to {data_2d.shape}")
        return data_2d
    else:
        raise ValueError(f"Unexpected data dimensions: {data_3d.ndim}")


def create_column_names(num_features, include_target=False):
    """
    Create descriptive column names for the features.
    
    Args:
        num_features (int): Number of feature columns
        include_target (bool): Whether to add 'target' column name
        
    Returns:
        list: Column names like ['feature_0', 'feature_1', ..., 'target']
    """
    names = [f"feature_{i}" for i in range(num_features)]
    if include_target:
        names.append("target")
    return names


def convert_classification_dataset(input_dir, output_dir):
    """
    Convert classification dataset (features + labels) to CSV.
    
    Args:
        input_dir (str): Directory containing .npy files
        output_dir (str): Directory to save CSV file
    """
    print("\n" + "="*70)
    print("CONVERTING CLASSIFICATION DATASET")
    print("="*70)
    
    data_path = os.path.join(input_dir, "classification_data.npy")
    labels_path = os.path.join(input_dir, "classification_labels.npy")
    
    # Load data
    print("\nLoading classification data...")
    data = load_npy_file(data_path)
    if data is None:
        print("✗ Skipping classification: data file not found")
        return
    
    print("\nLoading classification labels...")
    labels = load_npy_file(labels_path)
    if labels is None:
        print("✗ Skipping classification: labels file not found")
        return
    
    # Reshape 3D to 2D if needed
    print("\nReshaping data...")
    data_2d = reshape_3d_to_2d(data)
    
    # Create DataFrame
    print("\nCreating DataFrame...")
    num_features = data_2d.shape[1]
    column_names = create_column_names(num_features, include_target=True)
    
    # Combine features and labels
    combined_data = np.column_stack([data_2d, labels])
    df = pd.DataFrame(combined_data, columns=column_names)
    
    # Save to CSV
    output_path = os.path.join(output_dir, "classification_dataset.csv")
    df.to_csv(output_path, index=False)
    print(f"✓ Saved: {output_path}")
    print(f"  Shape: {df.shape} (samples, features + target)")
    
    # Show preview
    print("\nData preview (first 5 rows):")
    print(df.head())


def convert_forecasting_dataset(input_dir, output_dir):
    """
    Convert forecasting dataset (features only) to CSV.
    
    Args:
        input_dir (str): Directory containing .npy files
        output_dir (str): Directory to save CSV file
    """
    print("\n" + "="*70)
    print("CONVERTING FORECASTING DATASET")
    print("="*70)
    
    data_path = os.path.join(input_dir, "forecasting_data.npy")
    
    # Load data
    print("\nLoading forecasting data...")
    data = load_npy_file(data_path)
    if data is None:
        print("✗ Skipping forecasting: data file not found")
        return
    
    # Reshape 3D to 2D if needed
    print("\nReshaping data...")
    data_2d = reshape_3d_to_2d(data)
    
    # Create DataFrame
    print("\nCreating DataFrame...")
    num_features = data_2d.shape[1]
    column_names = create_column_names(num_features, include_target=False)
    
    df = pd.DataFrame(data_2d, columns=column_names)
    
    # Save to CSV
    output_path = os.path.join(output_dir, "forecasting_dataset.csv")
    df.to_csv(output_path, index=False)
    print(f"✓ Saved: {output_path}")
    print(f"  Shape: {df.shape} (samples, features)")
    
    # Show preview
    print("\nData preview (first 5 rows):")
    print(df.head())


def main():
    """
    Main function to orchestrate the conversion process.
    """
    print("\n" + "="*70)
    print("NPY TO CSV CONVERTER")
    print("="*70)
    
    # Define paths relative to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))
    
    input_dir = os.path.join(project_root, "data", "processed")
    output_dir = os.path.join(project_root, "data", "processed", "csv")
    
    print(f"\nInput directory:  {input_dir}")
    print(f"Output directory: {output_dir}")
    
    # Check if input directory exists
    if not os.path.exists(input_dir):
        print(f"✗ Error: Input directory not found: {input_dir}")
        sys.exit(1)
    
    # Create output directory
    setup_output_directory(output_dir)
    
    # Convert datasets
    try:
        convert_classification_dataset(input_dir, output_dir)
        convert_forecasting_dataset(input_dir, output_dir)
        
        print("\n" + "="*70)
        print("✓ CONVERSION COMPLETE")
        print("="*70)
        print("\nCSV files are ready for inspection!")
        
    except Exception as e:
        print(f"\n✗ Error during conversion: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
