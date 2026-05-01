# Attention, LSTM, and Transformer Comparison

## Purpose of experiment

This experiment isolates two goals on the standardized synthetic dataset:

1. Visualize Transformer attention over timesteps.
2. Compare standalone LSTM and attention-capable Transformer models on the same forecasting and classification splits.

## Why attention visualization is useful

Attention heatmaps show how strongly each timestep attends to other timesteps in the input window. This makes it easier to interpret which parts of a length-50 sequence the Transformer focuses on when generating predictions.

## How LSTM and Transformer differ

- LSTM reads the sequence recurrently and compresses information through hidden states.
- Transformer reads the full sequence with self-attention and can relate distant timesteps directly.

## Forecasting setup

- Data source: `outputs/standardized_synthetic_pipeline/data/forecasting_*.npy`
- Input shape: `(samples, 50, 1)`
- Models: standalone LSTM regressor and attention-capable Transformer regressor
- Metrics: MAE, RMSE, and MAPE when safe

## Classification setup

- Data source: `outputs/standardized_synthetic_pipeline/data/classification_*.npy`
- Input shape: `(samples, 50, 1)`
- Models: standalone LSTM classifier and attention-capable Transformer classifier
- Metrics: accuracy, precision, recall, and F1-score

## Saved outputs

- `checkpoints/`: saved experiment checkpoints
- `tables/`: metrics tables, attention importance CSVs, and training history
- `plots/`: model comparison plots
- `predictions/`: per-sample predictions
- `logs/`: experiment run logs
- `attention/`: Transformer attention heatmaps and timestep-importance plots

## Command to run

```bash
python src/comparison_experiments/run_attention_and_comparison.py
```
