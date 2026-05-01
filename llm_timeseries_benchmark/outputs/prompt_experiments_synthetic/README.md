# Synthetic Prompt Engineering Experiments

This directory contains results from isolated prompt engineering experiments on synthetic datasets.

## Experiment Purpose

This experiment compares three simulated prompt-engineering strategies on synthetic time series data:
- **zero_shot**: Basic prediction rules without examples
- **few_shot**: Uses statistical patterns and simple heuristics
- **chain_of_thought**: Incorporates reasoning about trends, patterns, and temporal dynamics

## Prompt Strategies

### Forecasting Task
- **zero_shot**: Predict the last value in the sequence
- **few_shot**: Predict average of the last 5 values
- **chain_of_thought**: Predict last value plus average trend from the last 10 differences

### Classification Task
- **zero_shot**: Simple mean-based class prediction
- **few_shot**: Use mean and standard deviation rules
- **chain_of_thought**: Use trend, variance, and sequence-shape reasoning

## Data
- Uses only synthetic datasets from `data/processed/`
- Forecasting: Raw time series windowed into sequences of length 50
- Classification: Pre-processed windowed sequences of length 50
- Chronological split: First 80% for training, final 20% for testing

## Saved Outputs

### Tables (`tables/`)
- `prompt_forecasting_results.csv`: Forecasting metrics (MAE, RMSE, MAPE)
- `prompt_classification_results.csv`: Classification metrics (accuracy, precision, recall, F1)

### Predictions (`predictions/`)
- `prompt_forecasting_predictions.csv`: Detailed forecasting predictions and errors
- `prompt_classification_predictions.csv`: Detailed classification predictions and correctness

### Plots (`plots/`)
**Forecasting:**
- `prompt_forecasting_mae_comparison.png`: MAE comparison across strategies
- `prompt_forecasting_actual_vs_predicted_[strategy].png`: Scatter plots of true vs predicted
- `prompt_forecasting_error_distribution_[strategy].png`: Error distribution histograms

**Classification:**
- `prompt_classification_accuracy_comparison.png`: Accuracy comparison across strategies
- `prompt_classification_confusion_matrix_[strategy].png`: Confusion matrices
- `prompt_classification_class_distribution_[strategy].png`: Predicted class distributions

### Logs (`logs/`)
- `synthetic_prompt_experiments.log`: Detailed execution log

## Command to Run

```bash
python src/experiments/synthetic_prompt_experiments.py
```

## Notes

- This is an isolated experiment that does not modify existing benchmark files
- All plots use matplotlib Agg backend for headless operation
- Data shapes are safely handled (supports both 2D and 3D arrays)
- Missing data files will trigger clear error messages with instructions
