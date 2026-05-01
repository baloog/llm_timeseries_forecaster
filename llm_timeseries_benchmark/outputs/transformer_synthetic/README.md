# Synthetic Transformer Experiment

## Overview

This directory contains results from training PyTorch Transformer models on the standardized synthetic time series dataset. The experiment includes both forecasting (regression) and classification tasks, with comprehensive evaluation metrics, predictions, and visualizations.

## Purpose

The Synthetic Transformer Experiment was created to:

1. **Validate Transformer Architecture** - Demonstrate that PyTorch Transformers can learn time series patterns
2. **Establish Baseline Performance** - Create a reference point for comparing against other methods
3. **Test on Standardized Data** - Use properly normalized, chronologically split data to prevent data leakage
4. **Prepare for Real Data** - Validate the pipeline before applying to real weather/electricity data

## Dataset

### Source
Standardized synthetic time series dataset from:
```
outputs/standardized_synthetic_pipeline/
```

### Characteristics
- **Forecasting**: 950 sequences, 50 timesteps, 1 feature
  - Train: 665 samples
  - Validation: 142 samples
  - Test: 143 samples
  
- **Classification**: 500 sequences, 50 timesteps, 1 feature
  - 3 balanced classes
  - Train: 350 samples
  - Validation: 75 samples
  - Test: 75 samples

- **Normalization**: StandardScaler fit on training data only
- **Split Strategy**: Chronological (70% train, 15% val, 15% test)

## Model Architecture

### Transformer Design

**Input Processing**
```
Raw Input (batch, 50, 1)
    ↓
Linear Projection to d_model
    ↓
Positional Encoding (sinusoidal)
    ↓
Transformer Encoder Layers
    ↓
Mean Pooling over Sequence
    ↓
Output Layer
```

### Hyperparameters
- **d_model**: 64 (model dimension)
- **nhead**: 4 (number of attention heads)
- **num_layers**: 2 (stacked encoder layers)
- **dim_feedforward**: 128 (feedforward network dimension)
- **dropout**: 0.1 (regularization)
- **batch_size**: 32
- **learning_rate**: 0.001 (Adam optimizer)
- **epochs**: 30
- **early_stopping_patience**: 5 (based on validation loss)

### Why These Hyperparameters?

1. **d_model=64**: Efficient for sequences of length 50, balances capacity and efficiency
2. **nhead=4**: Divides d_model into 4 attention heads (16 dims each)
3. **num_layers=2**: Sufficient for synthetic patterns, prevents overfitting
4. **dim_feedforward=128**: 2x expansion in feedforward layer (standard practice)
5. **Early stopping**: Prevents overfitting on validation set

## Forecasting Task

### Setup
- **Input**: Time series sequences of length 50
- **Output**: Single numeric prediction (next value)
- **Loss**: Mean Squared Error (MSE)
- **Optimizer**: Adam (lr=0.001)

### Evaluation Metrics
- **MAE** (Mean Absolute Error): Average prediction error
- **RMSE** (Root Mean Squared Error): Penalizes larger errors
- **MAPE** (Mean Absolute Percentage Error): Relative error percentage

### Outputs

**Checkpoints**
- `best_transformer_forecasting.pt` - Best model weights

**Tables**
- `transformer_forecasting_results.csv` - Test set metrics (MAE, RMSE, MAPE)

**Predictions**
- `transformer_forecasting_predictions.csv` - Per-sample predictions with errors

**Plots**
- `transformer_forecasting_actual_vs_predicted.png` - Comparison of actual vs predicted values
- `transformer_forecasting_error_distribution.png` - Distribution of prediction errors
- `transformer_forecasting_loss_curve.png` - Training and validation loss curves

## Classification Task

### Setup
- **Input**: Time series sequences of length 50
- **Output**: Class logits for 3 classes (0, 1, 2)
- **Loss**: Cross Entropy Loss
- **Optimizer**: Adam (lr=0.001)

### Evaluation Metrics
- **Accuracy**: Proportion of correct predictions
- **Precision**: True positives / (true positives + false positives)
- **Recall**: True positives / (true positives + false negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Per-class performance breakdown

### Outputs

**Checkpoints**
- `best_transformer_classification.pt` - Best model weights

**Tables**
- `transformer_classification_results.csv` - Test set metrics (Accuracy, Precision, Recall, F1)

**Predictions**
- `transformer_classification_predictions.csv` - Per-sample predictions and correctness

**Plots**
- `transformer_classification_confusion_matrix.png` - Per-class prediction breakdown
- `transformer_classification_class_distribution.png` - Predicted vs actual class counts
- `transformer_classification_loss_curve.png` - Training and validation loss curves

## Shared Outputs

### Training History
- `tables/transformer_training_history.csv` - Per-epoch losses for both tasks

### Logs
- `logs/synthetic_transformer.log` - Complete execution log including:
  - Device information (CPU/GPU)
  - Data shapes and sample counts
  - Model architecture details
  - Per-epoch training progress
  - Early stopping information
  - Final test metrics
  - Output file paths

## How This Prepares for Advanced Work

### Why Transformers?
1. **Attention Mechanism**: Learns long-range dependencies in time series
2. **Parallelizable**: Can process entire sequences in parallel (vs RNNs)
3. **Positional Encoding**: Captures temporal ordering explicitly
4. **Scalable**: Works well as model size increases

### Why This Dataset?
1. **Standardized**: Proper normalization prevents training issues
2. **Balanced Splits**: No temporal leakage between train/val/test
3. **Synthetic Patterns**: Controlled difficulty for debugging
4. **Ready for Scaling**: Easy to move to real data pipeline

### Next Steps

After validating on synthetic data, the pipeline is ready to:

1. ✅ Train on real weather and electricity data
2. ✅ Add more Transformer layers for complexity
3. ✅ Implement ensemble methods
4. ✅ Fine-tune hyperparameters per task
5. ✅ Compare against other architectures (LSTM, CNN, etc.)

## Usage

### Running the Experiment

```bash
# From project root
python src/transformer_experiments/run_synthetic_transformer.py
```

### Expected Output

```
======================================================================
SYNTHETIC TRANSFORMER EXPERIMENT
======================================================================
Device: cuda  # or cpu

Model Hyperparameters:
  d_model: 64
  nhead: 4
  num_layers: 2
  ...

======================================================================
FORECASTING TASK
======================================================================
Train batches: 21
Val batches: 5
Test batches: 5
Input dimension: 1
Model parameters: 17217

Epoch 1/30 - Train Loss: 0.426218, Val Loss: 0.412847
Epoch 2/30 - Train Loss: 0.401233, Val Loss: 0.387234
... [more epochs] ...

======================================================================
EVALUATING FORECASTING MODEL
======================================================================
MAE: 0.123456
RMSE: 0.154321
MAPE: 12.34%

... [classification results] ...

======================================================================
EXPERIMENT COMPLETE
======================================================================
All outputs saved to: F:\...\outputs\transformer_synthetic
```

### Loading Trained Models

```python
import torch
from transformer_experiments.synthetic_transformer_model import (
    TimeSeriesTransformerRegressor,
    TimeSeriesTransformerClassifier
)

# Load forecasting model
forecast_model = TimeSeriesTransformerRegressor(input_dim=1, d_model=64)
forecast_model.load_state_dict(
    torch.load('outputs/transformer_synthetic/checkpoints/best_transformer_forecasting.pt')
)

# Load classification model
class_model = TimeSeriesTransformerClassifier(input_dim=1, num_classes=3, d_model=64)
class_model.load_state_dict(
    torch.load('outputs/transformer_synthetic/checkpoints/best_transformer_classification.pt')
)

# Use for inference
forecast_model.eval()
with torch.no_grad():
    predictions = forecast_model(input_tensor)
```

## File Structure

```
outputs/transformer_synthetic/
├── checkpoints/
│   ├── best_transformer_forecasting.pt
│   └── best_transformer_classification.pt
├── tables/
│   ├── transformer_forecasting_results.csv
│   ├── transformer_classification_results.csv
│   └── transformer_training_history.csv
├── plots/
│   ├── transformer_forecasting_actual_vs_predicted.png
│   ├── transformer_forecasting_error_distribution.png
│   ├── transformer_forecasting_loss_curve.png
│   ├── transformer_classification_confusion_matrix.png
│   ├── transformer_classification_class_distribution.png
│   └── transformer_classification_loss_curve.png
├── predictions/
│   ├── transformer_forecasting_predictions.csv
│   └── transformer_classification_predictions.csv
├── logs/
│   └── synthetic_transformer.log
└── README.md (this file)
```

## Key Implementation Details

### PositionalEncoding
- Uses sinusoidal encoding with different frequencies
- Each position has a unique encoding
- Works with batch_first=True PyTorch convention

### TimeSeriesTransformerRegressor
- Projects input from 1D to d_model dimensions
- Applies positional encoding to preserve sequence order
- Uses multi-head attention to capture patterns
- Mean-pools over sequence dimension
- Single linear layer outputs numeric prediction

### TimeSeriesTransformerClassifier
- Same architecture as regressor for first 4 steps
- Output layer projects to num_classes dimensions
- CrossEntropyLoss handles multi-class classification
- Argmax used to convert logits to class predictions

## Reproducibility

All results are reproducible through:
1. **Fixed Random Seeds**: set_seed(42) sets numpy, torch, cuda seeds
2. **Chronological Splits**: No shuffling, preserves time series order
3. **Standardized Data**: Scalers fit on training data only
4. **Logged Hyperparameters**: All settings recorded in log file

## Troubleshooting

### Out of Memory Error
Reduce batch_size in the script or use CPU mode.

### Poor Performance
1. Check that standardized data was generated correctly
2. Verify all input files exist and have expected shapes
3. Try increasing num_layers or d_model

### GPU Not Being Used
PyTorch should auto-detect CUDA. Check output for "Device: cuda". If not:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## References

- Attention Is All You Need (Vaswani et al., 2017)
- PyTorch Transformer Documentation
- Time Series Forecasting with Transformers (Temporal Fusion Transformer)

---

**Created**: 2026-04-27  
**Purpose**: Validate Transformer architecture on synthetic time series  
**Status**: Complete and ready for real data experiments
