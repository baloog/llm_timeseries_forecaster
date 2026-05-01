# Standardized Synthetic Dataset Pipeline

## Overview

This module provides a clean, reproducible pipeline for standardizing synthetic time series data before training Transformer models. It implements best practices for data preparation, including proper train/validation/test splits and careful normalization to prevent data leakage.

## Why This Pipeline?

### 1. **Chronological Splits (No Shuffling)**
Time series data must be split chronologically to preserve temporal dependencies:
- **Train**: First 70% of samples
- **Validation**: Next 15% of samples  
- **Test**: Final 15% of samples

This prevents the model from learning patterns that would not exist in real deployment scenarios.

### 2. **Fit Scalers on Training Data Only**
Normalization parameters (mean, std) are learned **only** from the training set:
- Prevents data leakage: validation and test statistics don't influence training
- Simulates real-world scenario: test data is unknown at training time
- Both input features and targets are independently normalized

### 3. **Safe Shape Handling**
Automatically converts 2D data to 3D format required by Transformers:
- Input: `(samples, sequence_length)` → Output: `(samples, sequence_length, 1)`
- Logs all shape transformations for reproducibility

### 4. **Separate Scalers for Targets**
Forecasting targets use a separate scaler to maintain independence:
- Input scaler: Applied to features only
- Target scaler: Applied to forecasting targets only
- Both fit on training data to prevent leakage

### 5. **Comprehensive Metadata**
Generates detailed tables and logs:
- Dataset split summary (shapes, sizes, feature counts)
- Class distribution across all splits
- Distribution plots for validation
- Complete execution logs

## Dataset Preparation

### Input Files (Required)
```
data/processed/
├── forecasting_data.npy          (1000,) - Raw forecasting time series
├── classification_data.npy       (500, 50) - Classification sequences
└── classification_labels.npy     (500,) - Class labels (0, 1, 2)
```

### Output Files (Generated)

#### Standardized Data
```
outputs/standardized_synthetic_pipeline/data/
├── forecasting_X_train.npy       (532, 50, 1) - Training features
├── forecasting_X_val.npy         (114, 50, 1) - Validation features
├── forecasting_X_test.npy        (114, 50, 1) - Test features
├── forecasting_y_train.npy       (532, 1) - Training targets
├── forecasting_y_val.npy         (114, 1) - Validation targets
├── forecasting_y_test.npy        (114, 1) - Test targets
├── classification_X_train.npy    (350, 50, 1) - Training features
├── classification_X_val.npy      (75, 50, 1) - Validation features
├── classification_X_test.npy     (75, 50, 1) - Test features
├── classification_y_train.npy    (350,) - Training labels
├── classification_y_val.npy      (75,) - Validation labels
├── classification_y_test.npy     (75,) - Test labels
├── forecasting_X_scaler.pkl      - StandardScaler for forecasting inputs
├── forecasting_y_scaler.pkl      - StandardScaler for forecasting targets
├── classification_X_scaler.pkl   - StandardScaler for classification inputs
└── classification_y_scaler.pkl   - Placeholder (not used, labels are integers)
```

#### Metadata Tables
```
outputs/standardized_synthetic_pipeline/tables/
├── dataset_split_summary.csv     - Detailed split information
└── class_distribution.csv        - Class counts per split
```

#### Plots
```
outputs/standardized_synthetic_pipeline/plots/
├── forecasting_target_distribution_train_val_test.png
└── classification_distribution_train_val_test.png
```

#### Logs
```
outputs/standardized_synthetic_pipeline/logs/
└── standardize_synthetic_dataset.log    - Execution log
```

## Usage

### Basic Execution
```bash
cd f:\PythonProject\git_repo_rev\llm_timeseries_benchmark
python src/standardized_pipeline/standardize_synthetic_dataset.py
```

### Expected Output
```
======================================================================
STANDARDIZED SYNTHETIC DATASET PIPELINE
======================================================================
Project root: f:\PythonProject\git_repo_rev\llm_timeseries_benchmark
Data directory: f:\PythonProject\git_repo_rev\llm_timeseries_benchmark\data\processed
Output directory: f:\PythonProject\git_repo_rev\llm_timeseries_benchmark\outputs\standardized_synthetic_pipeline

======================================================================
LOADING SYNTHETIC DATA
======================================================================
Found: f:\...\forecasting_data.npy
Found: f:\...\classification_data.npy
Found: f:\...\classification_labels.npy
Loaded X_forecast shape: (1000,)
Created windows - X shape: (950, 50), y shape: (950,)
Loaded X_class shape: (500, 50)
Loaded y_class shape: (500,)
Class distribution: [167 167 166]

... [more detailed logs] ...

======================================================================
STANDARDIZATION COMPLETE
======================================================================
All outputs saved to: f:\...\standardized_synthetic_pipeline
```

## Transformer Model Preparation

This standardized pipeline prepares data perfectly for Transformer training:

### Why It Works
1. **Proper Shape**: 3D arrays `(batch, seq_len, features)` match Transformer expectations
2. **No Data Leakage**: Scalers fit on training data only
3. **Chronological Order**: Temporal patterns preserved
4. **Normalized Inputs**: Improves training stability and convergence
5. **Separate Scalers**: Forecasting targets scaled independently

### Using Standardized Data in Models

```python
import numpy as np
import joblib

# Load standardized data
X_train = np.load('outputs/standardized_synthetic_pipeline/data/forecasting_X_train.npy')
y_train = np.load('outputs/standardized_synthetic_pipeline/data/forecasting_y_train.npy')
X_val = np.load('outputs/standardized_synthetic_pipeline/data/forecasting_X_val.npy')
y_val = np.load('outputs/standardized_synthetic_pipeline/data/forecasting_y_val.npy')

# Load scalers for inverse transformation
X_scaler = joblib.load('outputs/standardized_synthetic_pipeline/data/forecasting_X_scaler.pkl')
y_scaler = joblib.load('outputs/standardized_synthetic_pipeline/data/forecasting_y_scaler.pkl')

# Train your Transformer model
# model.fit(X_train, y_train, validation_data=(X_val, y_val), ...)

# Inverse transform predictions back to original scale
# predictions_original = y_scaler.inverse_transform(predictions)
```

## Implementation Details

### Chronological Split Logic
```python
train_idx = int(n_samples * 0.70)  # First 70%
val_idx = train_idx + int(n_samples * 0.15)  # Next 15%
# test = remaining 15%
```

### Normalization Steps
1. Extract training set from input features
2. Fit StandardScaler on training set only
3. Transform train, validation, and test using the same scaler
4. Repeat for targets with a separate scaler

### Shape Handling
- **2D Input** `(samples, features)` → **3D Output** `(samples, features, 1)`
- **3D Input** `(samples, features, channels)` → **Keep As-Is**

## Dependencies
- numpy
- pandas
- matplotlib
- scikit-learn
- joblib

## Troubleshooting

### Missing Data Files
If you see:
```
ERROR: MISSING: data/processed/forecasting_data.npy
```

Run the data generation:
```python
from src.preprocessing.synthetic_data import generate_and_save_demo_data
generate_and_save_demo_data()
```

### Shape Mismatch Errors
The script handles 2D→3D conversion automatically. Check logs for shape information:
```bash
grep "shape" outputs/standardized_synthetic_pipeline/logs/standardize_synthetic_dataset.log
```

### Scaler File Issues
Scalers are saved with joblib and can be loaded:
```python
import joblib
X_scaler = joblib.load('outputs/standardized_synthetic_pipeline/data/forecasting_X_scaler.pkl')
```

## Next Steps

After standardization, this data is ready for:
1. ✅ Transformer model training
2. ✅ Time series forecasting with attention mechanisms
3. ✅ Classification with context understanding
4. ✅ Comparative benchmarking against baseline methods
5. ✅ Hyperparameter tuning and model selection

---

**Created**: 2026-04-27  
**Purpose**: Prepare clean, reproducible standardized dataset for Transformer models  
**Status**: Ready for production use
