# Project Understanding Report

## Overview

### Project Title
LLM Time Series Benchmark Framework

### What the project is
This repository is a modular benchmark for comparing several approaches on synthetic time-series tasks:

- Forecasting: predict the next value from a recent history window.
- Classification: assign a waveform class to a full synthetic sequence.

The implemented comparison set is:

- `lstm`: a real trainable PyTorch baseline.
- `direct_query`: a heuristic that mimics text-prompted LLM reasoning.
- `prompt_design`: a more structured heuristic prompt-based variant.
- `tokenization`: a discrete bucket / token-pattern method.
- `finetune_llm`: placeholder only.
- `model_integration`: placeholder only.

Important implementation fact: the so-called LLM methods are not connected to a real API in the current codebase. They are heuristic simulators designed to look like future LLM integration points.

## Folder And File Roles

### Actual repository structure

```text
llm_timeseries_benchmark/
├── README.md
├── requirements.txt
├── PROJECT_UNDERSTANDING_REPORT.md
├── configs/
│   ├── classification.yaml
│   ├── default.yaml
│   └── forecasting.yaml
├── data/
│   └── processed/
│       ├── classification_data.npy
│       ├── classification_labels.npy
│       ├── forecasting_data.npy
│       └── csv/
│           ├── classification_dataset.csv
│           └── forecasting_dataset.csv
├── outputs/
│   ├── checkpoints/
│   │   └── lstm_model.pth
│   ├── logs/
│   │   └── llm_timeseries_benchmark.log
│   ├── plots/
│   │   ├── classification_direct_query.png
│   │   ├── classification_lstm.png
│   │   ├── classification_lstm_history.png
│   │   ├── classification_prompt_design.png
│   │   ├── classification_tokenization.png
│   │   ├── forecasting_comparison.png
│   │   ├── forecasting_direct_query.png
│   │   ├── forecasting_lstm.png
│   │   ├── forecasting_lstm_history.png
│   │   ├── forecasting_prompt_design.png
│   │   └── forecasting_tokenization.png
│   └── tables/
│       ├── classification_direct_query_metrics.csv/json
│       ├── classification_lstm_metrics.csv/json
│       ├── classification_prompt_design_metrics.csv/json
│       ├── classification_tokenization_metrics.csv/json
│       ├── forecasting_direct_query_metrics.csv/json
│       ├── forecasting_lstm_metrics.csv/json
│       ├── forecasting_prompt_design_metrics.csv/json
│       ├── forecasting_tokenization_metrics.csv/json
│       └── forecasting_results.csv/json
└── src/
    ├── __init__.py
    ├── main.py
    ├── baselines/
    │   ├── __init__.py
    │   └── lstm.py
    ├── evaluation/
    │   ├── __init__.py
    │   ├── compare_methods.py
    │   ├── datad_visual.py
    │   ├── metrics.py
    │   └── plots.py
    ├── methods/
    │   ├── __init__.py
    │   ├── direct_query.py
    │   ├── finetune_llm.py
    │   ├── model_integration.py
    │   ├── prompt_design.py
    │   └── tokenization.py
    ├── preprocessing/
    │   ├── __init__.py
    │   ├── loader.py
    │   ├── normalize.py
    │   ├── synthetic_data.py
    │   └── windowing.py
    └── utils/
        ├── __init__.py
        ├── config.py
        ├── convert_npy_to_csv.py
        ├── helpers.py
        └── logger.py
```

### Most important files

| File | Role / Purpose | Key functions / classes | Why it matters |
|---|---|---|---|
| `src/main.py` | Main CLI entry point and run orchestration | `run_single_method()`, `_run_lstm()`, `_run_direct_query()`, `_run_prompt_design()`, `_run_tokenization()`, `main()` | Defines the real execution flow from CLI to data loading, method selection, metrics, plots, and saved files |
| `src/preprocessing/synthetic_data.py` | Synthetic raw data generation and saving/loading | `generate_forecasting_data()`, `generate_classification_data()`, `save_data()`, `load_data()`, `generate_and_save_demo_data()` | Core source of both datasets |
| `src/preprocessing/loader.py` | Unified data loading and preprocessing | `DataLoader`, `load_forecasting_data()`, `load_classification_data()` | Central data flow logic used by the pipeline |
| `src/preprocessing/windowing.py` | Converts time series into supervised windows | `create_sliding_windows()`, `create_classification_windows()`, `train_test_split_windows()` | Defines the shapes the models actually consume |
| `src/preprocessing/normalize.py` | Normalization and denormalization | `Normalizer`, `normalize_data()` | Applies min-max or z-score scaling |
| `src/baselines/lstm.py` | Classical baseline model | `LSTMModel`, `LSTMTrainer` | Only fully trainable model in the repository |
| `src/methods/direct_query.py` | Heuristic “query the LLM” simulation | `DirectQueryForecasting`, `DirectQueryClassification` | First LLM-inspired baseline |
| `src/methods/prompt_design.py` | Prompt-enriched heuristic variant | `PromptDesignForecasting`, `PromptDesignClassification` | Adds in-context examples and feature-guided scoring |
| `src/methods/tokenization.py` | Discrete token-based method | `TimeSeriesTokenizer`, `TokenizationForecasting`, `TokenizationClassification` | Treats time series as token sequences |
| `src/methods/finetune_llm.py` | Placeholder fine-tuning API scaffold | `BaseLLMFineTuner`, `LLMFineTunerPlaceholder`, `create_finetuner()` | Signals intended future real LLM fine-tuning path |
| `src/methods/model_integration.py` | Placeholder hybrid architecture scaffold | `BaseHybridModel`, `HybridModelPlaceholder`, `create_hybrid_model()` | Signals intended encoder + LLM fusion path |
| `src/evaluation/metrics.py` | Metrics for both tasks | `ForecastingMetrics`, `ClassificationMetrics`, `compute_metrics()` | Defines how success is measured |
| `src/evaluation/plots.py` | Plot generation | `TimeSeriesPlotter`, `plot_results()` | Generates result figures and history plots |
| `src/evaluation/compare_methods.py` | Benchmark-all orchestration | `MethodBenchmark`, `run_benchmark()` | Used when `--method all` is selected |
| `src/utils/config.py` | YAML config loader | `Config`, `load_config()` | Loads config files, though CLI integration is shallow |
| `src/utils/convert_npy_to_csv.py` | Inspection/export utility | `convert_classification_dataset()`, `convert_forecasting_dataset()` | Explains how the `.csv` views were produced |
| `configs/*.yaml` | Task-specific settings | YAML sections under `data`, `lstm`, `prompt_design`, etc. | Intended experiment settings |
| `data/processed/*.npy` | Saved processed/raw-synthetic arrays | N/A | Real data artifacts used by the project |
| `outputs/*` | Saved experiment artifacts | N/A | Evidence of completed runs and output interpretation |

### Core files by subsystem

#### Data generation
- `src/preprocessing/synthetic_data.py`

#### Preprocessing
- `src/preprocessing/loader.py`
- `src/preprocessing/windowing.py`
- `src/preprocessing/normalize.py`

#### Model methods
- `src/baselines/lstm.py`
- `src/methods/direct_query.py`
- `src/methods/prompt_design.py`
- `src/methods/tokenization.py`
- `src/methods/finetune_llm.py`
- `src/methods/model_integration.py`

#### Evaluation
- `src/evaluation/metrics.py`
- `src/evaluation/plots.py`
- `src/evaluation/compare_methods.py`
- `src/evaluation/datad_visual.py`

#### Configs
- `configs/default.yaml`
- `configs/forecasting.yaml`
- `configs/classification.yaml`

#### Outputs
- `outputs/plots/*`
- `outputs/tables/*`
- `outputs/logs/llm_timeseries_benchmark.log`
- `outputs/checkpoints/lstm_model.pth`

## Data Generation

### What “raw data” means in this project
There is no separate populated `data/raw/` dataset in the actual repository state. In this codebase, “raw data” effectively means the synthetic arrays produced by `generate_forecasting_data()` and `generate_classification_data()` before windowing and normalization. Those arrays are then saved directly into `data/processed/`, so the saved `.npy` files are synthetic source data, not already windowed train/test tensors.

### Whether data is saved or generated on the fly
- If files already exist, `DataLoader.load()` calls `load_data()` and uses them.
- If files do not exist, `DataLoader.load()` catches `FileNotFoundError`, calls `generate_and_save_demo_data()`, then loads them.
- `src/main.py --generate-data` also explicitly regenerates and saves the demo datasets.

### Forecasting synthetic data generation

Implemented in `generate_forecasting_data(n_samples=1000, noise_level=0.1, seed=42) -> np.ndarray`

#### Components from the code
- Time index: `t = np.arange(n_samples, dtype=np.float32)`
- Trend:
  - `trend = 0.003 * t + 0.0001 * t**1.5 / 1000.0`
- Seasonality 1:
  - amplitude `2.0`
  - period about `60`
  - formula `2.0 * np.sin(2 * np.pi * t / 60)`
- Seasonality 2:
  - amplitude `1.0`
  - period about `20`
  - phase shift `+ np.pi / 3`
- Seasonality 3:
  - amplitude `0.5`
  - period about `200`
  - phase shift `+ np.pi / 6`
- Local variation / momentum:
  - initialized `momentum = np.zeros(n_samples)`
  - recurrence `momentum[i] = 0.4 * momentum[i - 1] + np.random.randn() * 0.2`
- Noise:
  - Gaussian noise `noise_level * np.random.randn(n_samples)`

#### Final forecasting raw array
- Combination:
  - `data = trend + seasonality_1 + seasonality_2 + seasonality_3 + momentum + noise`
- Return type:
  - `np.ndarray` of shape `(n_samples,)`
- Saved demo default:
  - `forecasting_data.npy` with shape `(1000,)`

### Classification synthetic data generation

Implemented in `generate_classification_data(n_samples=500, sequence_length=50, n_classes=3, noise_level=0.05, seed=42) -> Tuple[np.ndarray, np.ndarray]`

#### Number of classes
- Default `n_classes=3`
- Current generator logic explicitly creates 3 waveform styles:
  - Class 0
  - Class 1
  - Class 2

#### Base time axis
- For every sequence:
  - `t = np.arange(sequence_length) / sequence_length`

#### Per-sample variation
Every generated sequence includes:

- Amplitude scaling:
  - `amplitude_scale = np.random.uniform(0.7, 1.3)`
- Phase shift:
  - `phase_shift = np.random.uniform(0, 2 * np.pi)`
- Trend slope:
  - `trend_slope = np.random.uniform(-0.2, 0.3)`
  - `trend = trend_slope * t`
- Noise:
  - `noise_level * np.random.randn(sequence_length)`
- Value clipping:
  - `np.clip(sequence, -3.0, 3.0)`

#### Waveform per class

##### Class 0
- Smooth sinusoid:
  - `base_pattern = amplitude_scale * np.sin(2 * np.pi * t + phase_shift)`
- Final before noise:
  - `pattern = base_pattern + trend`

##### Class 1
- Square/pulse-like waveform:
  - `raw_square = np.sign(np.sin(2 * np.pi * t + phase_shift))`
  - `base_pattern = amplitude_scale * raw_square`
- Extra smoothing / transition layer:
  - `smooth_component = 0.3 * np.sin(4 * np.pi * t + phase_shift)`
- Final before noise:
  - `pattern = base_pattern + smooth_component + trend`

##### Class 2
- Sawtooth/triangular-like waveform:
  - `base_pattern = amplitude_scale * (2 * (t - np.floor(t + 0.5)))`
- Extra oscillation:
  - `oscillation = 0.2 * np.sin(4 * np.pi * t + phase_shift)`
- Final before noise:
  - `pattern = base_pattern + oscillation + trend`

#### Balancing
- Main balance rule:
  - `samples_per_class = n_samples // n_classes`
- With defaults:
  - `500 // 3 = 166` full samples per class
- Remainder handling:
  - `remainder = n_samples % n_classes`
  - extra samples assigned round-robin by `class_idx = sample_num % n_classes`
- Actual saved label counts:
  - class `0`: `167`
  - class `1`: `167`
  - class `2`: `166`

#### Final classification raw arrays
- `data` shape before saving: `(500, 50)`
- `labels` shape before saving: `(500,)`
- After generation, both are shuffled together with a single permutation.

### Actual saved raw-synthetic arrays in the repository

| File | Shape | Dtype | Meaning |
|---|---:|---|---|
| `data/processed/forecasting_data.npy` | `(1000,)` | `float32` | One continuous synthetic series |
| `data/processed/classification_data.npy` | `(500, 50)` | `float32` | 500 sequences of length 50 |
| `data/processed/classification_labels.npy` | `(500,)` | `int64` | Class label per sequence |

## Preprocessing / Cleaning

### Main preprocessing entry point
`DataLoader.load()` in `src/preprocessing/loader.py`

This is the real preprocessing flow used by the main pipeline.

### Raw generation to model input flow

```text
Synthetic generator output
-> save/load from data/processed/*.npy
-> task-specific windowing or sequence slicing
-> chronological train/test split
-> train-fit normalization
-> reshape for specific model if needed
-> method inference/training
```

### What cleaning is actually done

#### Forecasting
1. Load `forecasting_data.npy`
2. Flatten and create sliding windows via `create_sliding_windows()`
3. Chronologically split with `train_test_split_windows()`
4. Fit a normalizer on `X_train`
5. Apply the same normalizer to:
   - `X_train`
   - `X_test`
   - `y_train`
   - `y_test`
6. Cast to `float32`
7. Reshape `y_train` and `y_test` to `(-1, output_length)`

#### Classification
1. Load `classification_data.npy` and `classification_labels.npy`
2. Call `create_classification_windows()`
3. Because data is already 2D `(n_samples, seq_len)`, it does not create windows across samples
4. It simply slices each row to `window_length`:
   - `return data[:, :window_length], labels`
5. Chronologically split with `train_test_split_windows()`
6. Flatten only the training values for fitting the normalizer:
   - `X_train_flat = X_train.reshape(-1)`
7. Fit one scalar min/max or mean/std over all training values
8. Apply that normalizer to `X_train` and `X_test`
9. Labels are kept as integer class indices
10. Cast `X` to `float32`, `y` to `int64`

### Normalization method

Implemented in `src/preprocessing/normalize.py`

#### Supported methods
- `minmax`
- `zscore`

#### Default used in current code paths
- All default configs and default `DataLoader.load()` usage use `minmax`

#### Exact formulas

##### Min-max
`(data - min_val) / (max_val - min_val)`

##### Z-score
`(data - mean_val) / std_val`

#### Where normalization is applied

##### Forecasting
- Fit on `X_train`
- Apply to both input and target arrays
- This means target scaling uses the same scalar min/max or mean/std as training inputs

##### Classification
- Fit on flattened training values from all training sequences
- Apply to `X_train` and `X_test`
- Labels are never normalized

### Window creation

#### Forecasting windows
Implemented by `create_sliding_windows(data, input_length, output_length=1, step=1)`

Given a 1D series:
- each `X[i]` is `data[i:i+input_length]`
- each `y[i]` is `data[i+input_length:i+input_length+output_length]`

With saved forecasting data and defaults:
- raw series length: `1000`
- `input_length=10`
- `output_length=1`
- resulting windows:
  - `X` shape `(990, 10)`
  - `y` shape `(990, 1)`

#### Classification sequence preparation
Implemented by `create_classification_windows(data, labels, window_length, step=1)`

Actual behavior for this dataset:
- input `data` is already 2D `(500, 50)`
- function returns the first `window_length` values from each row and the same labels
- with `window_length=50`, nothing is truncated

Result:
- `X` shape `(500, 50)`
- `y` shape `(500,)`

### Train/val/test split handling

#### Actual split implemented
- Only train/test split exists in preprocessing
- `train_test_split_windows()` splits chronologically using array order
- default `train_ratio=0.8`

#### Actual shapes observed

##### Forecasting
- before split:
  - `X`: `(990, 10)`
  - `y`: `(990, 1)`
- after split:
  - `X_train`: `(792, 10)`
  - `X_test`: `(198, 10)`
  - `y_train`: `(792, 1)`
  - `y_test`: `(198, 1)`

##### Classification
- before split:
  - `X`: `(500, 50)`
  - `y`: `(500,)`
- after split:
  - `X_train`: `(400, 50)`
  - `X_test`: `(100, 50)`
  - `y_train`: `(400,)`
  - `y_test`: `(100,)`

#### Validation handling
- LSTM training uses `X_test` and `y_test` as validation data in both `main.py` and `compare_methods.py`
- There is no separate validation split created by preprocessing
- YAML keys such as `validation_split` exist, but no code actually uses them

### Shape transformations summary

#### Forecasting
`(1000,) -> (990, 10) inputs + (990, 1) targets -> (792, 10)/(198, 10) split -> LSTM adds feature dim to (792, 10, 1)`

#### Classification
`(500, 50) + (500,) -> (500, 50) + (500,) -> (400, 50)/(100, 50) split -> LSTM adds feature dim to (400, 50, 1)`

## Processed Data Explanation

### What files exist in `data/processed/`

#### NPY files
- `classification_data.npy`
- `classification_labels.npy`
- `forecasting_data.npy`

#### CSV files
- `csv/classification_dataset.csv`
- `csv/forecasting_dataset.csv`

### What each processed file contains

| File | Contains | Used for |
|---|---|---|
| `classification_data.npy` | 500 synthetic sequences, each length 50 | Classification task input source |
| `classification_labels.npy` | Integer class label for each sequence | Classification supervision |
| `forecasting_data.npy` | One synthetic continuous time series of length 1000 | Forecasting task input source |
| `csv/classification_dataset.csv` | Flattened sequence values plus one `target` column | Human inspection only |
| `csv/forecasting_dataset.csv` | One column named `feature_0` containing each time point | Human inspection only |

### What one row means

#### Classification CSV row
- One full sequence of 50 time points
- Last column `target` is the class label
- So rows represent complete labeled samples

#### Forecasting CSV row
- One single time point from the continuous series
- It is not a forecasting window
- It is a direct CSV dump of the saved 1D array

### Whether rows are full sequences, flattened windows, or points

| File | Row meaning |
|---|---|
| `classification_data.npy` | One full sequence |
| `classification_dataset.csv` | One full sequence flattened across columns |
| `forecasting_data.npy` | Entire series stored in one array, not row-based |
| `forecasting_dataset.csv` | One single time point per row |

### How labels are stored
- Classification labels are stored separately in `classification_labels.npy`
- In the CSV export they are appended as a `target` column

### What the model actually sees as input

#### Forecasting
- For heuristic methods:
  - input is a normalized numeric window of shape `(10,)`
- For LSTM:
  - input is reshaped to `(batch, 10, 1)`

#### Classification
- For heuristic methods:
  - input is a normalized sequence of shape `(50,)`
- For LSTM:
  - input is reshaped to `(batch, 50, 1)`

## Method Details

### 1. LSTM baseline

#### What it is trying to do
Provide a classical trainable neural baseline for both tasks.

#### Type
- Trained model
- Real implementation
- Not LLM-inspired

#### Input format
- Forecasting:
  - `(batch, seq_len, 1)` after reshape
- Classification:
  - `(batch, seq_len, 1)` after reshape

#### Output format
- Forecasting:
  - `(batch, 1)`
- Classification:
  - `(batch, n_classes)`

#### Main classes
- `LSTMModel`
- `LSTMTrainer`

#### How prediction is made
- Run LSTM over the sequence
- Take the last output time step
- Feed through a fully connected layer
- For classification, `argmax` is taken over class logits

### 2. Direct Query

#### What it is trying to do
Simulate sending a sequence as text to an LLM and parsing the response.

#### Type
- Heuristic
- Prompt-shaped simulation
- Not a real queried model

#### Forecasting input/output
- Input: numeric sequence `(seq_len,)`
- Output: one float prediction

#### Classification input/output
- Input: numeric sequence `(seq_len,)`
- Output: one integer class

#### Main classes
- `DirectQueryForecasting`
- `DirectQueryClassification`

#### Why it is LLM-inspired
- Builds textual prompts
- Has `query_model()` and `parse_response()` interfaces
- Designed so a real API could replace the heuristic later

### 3. Prompt Design

#### What it is trying to do
Improve the Direct Query idea with more structured prompting, examples, feature hints, and scoring.

#### Type
- Heuristic
- Prompt-engineering-inspired
- Not a real LLM

#### Main classes
- `PromptDesignForecasting`
- `PromptDesignClassification`

#### Why it is LLM-inspired
- Uses richer prompt templates
- Adds in-context examples
- Adds reasoning instructions and output formatting requirements

### 4. Tokenization

#### What it is trying to do
Convert numeric sequences into discrete token streams and make predictions from token patterns.

#### Type
- Token-based heuristic / pattern model
- Learns transitions and class patterns from training data
- LLM-inspired only in the sense that it treats time series like token sequences

#### Main classes
- `TimeSeriesTokenizer`
- `TokenizationForecasting`
- `TokenizationClassification`

### 5. Fine-tune LLM

#### What it is trying to do
Reserve an interface for future real LLM fine-tuning on time-series instruction-response pairs.

#### Type
- Placeholder
- Not implemented

### 6. Model Integration

#### What it is trying to do
Reserve an interface for future hybrid classical encoder + LLM models.

#### Type
- Placeholder
- Not implemented

## Prompt Details

### Direct Query forecasting prompt logic

Implemented by `DirectQueryForecasting.build_prompt(sequence)`

#### Prompt features computed
- `mean_val = np.mean(sequence)`
- `trend = sequence[-1] - sequence[0]`

#### Actual template structure

```text
Task: Forecast the next value in this time series.

Sequence: 0.76, 0.99, 1.36, ...

Statistics:
- Mean: ...
- Last value: ...
- Trend (last - first): ...

Based on the pattern and trend, predict the next value.
```

#### Query logic
Implemented by `DirectQueryForecasting.query_model(prompt)`

- Parses the line containing `Sequence:`
- Converts comma-separated values to floats
- Uses the last two values only:
  - `last_diff = values[-1] - values[-2]`
  - `next_value = values[-1] + last_diff`
- Returns a formatted response string

#### Response parsing
Implemented by `parse_response(response)`

- First looks for a line containing `next value is likely:`
- Otherwise falls back to first float found by regex

#### Important conclusion
Despite the prompt text, the actual prediction engine is simple linear extrapolation from the last two points.

### Direct Query classification prompt logic

Implemented by `DirectQueryClassification`

#### Handcrafted features used
- `mean`
- `std`
- `min`
- `max`
- `range`
- `peak_count`
- `zero_crossing_count`
- `avg_slope`
- `slope_sign_changes`
- `autocorrelation_lag1`
- `smoothness`

#### Learned class prototypes
- `fit(data, labels)` computes average feature values per class
- `self.class_prototypes[class_idx] = prototype`

#### Similarity logic
Implemented by `compute_similarity(features, prototype)`

- Normalized squared distance over feature space
- Feature-specific normalization factors:
  - peaks and zero crossings scaled by `20`
  - avg slope by `2`
  - range/min/max by `3`
  - smoothness/autocorr/std by `1`
  - mean by `2`
- Distance converted to similarity using:
  - `similarity = np.exp(-distance)`

#### Fallback heuristic score if no prototype exists
- Class 0:
  - smoothness, autocorrelation, low slope changes
- Class 1:
  - peaks and slope sign changes
- Class 2:
  - average slope and zero crossings

#### Actual prompt shape

```text
Task: Classify this time series into one of the given classes.

Sequence (first 20 values): ...

Extracted Features:
- Mean: ...
- Std Dev: ...
- Range: ...
- Peaks: ...
- Zero Crossings: ...
- Avg Slope: ...
- Slope Sign Changes: ...
- Autocorrelation: ...
- Smoothness: ...

Possible classes:
- Class 0: smooth sine-like oscillation with high periodicity
- Class 1: pulse-like pattern with distinct transitions and amplitude changes
- Class 2: sawtooth-like zigzag pattern with directional trends

Based on feature analysis, which class best describes this sequence?
```

#### Response parsing
- `parse_response()` extracts `Class (\d+)` with regex

### Prompt Design forecasting prompt logic

Implemented by `PromptDesignForecasting.build_prompt(sequence)`

#### Extra computed statistics over Direct Query
- `mean_val`
- `trend`
- `recent_trend = sequence[-1] - sequence[-5]` if possible
- `volatility = np.std(np.diff(sequence))`

#### Additional prompt behavior
- Adds pattern hints:
  - strong trend vs oscillatory behavior
  - low volatility vs high volatility
- Adds in-context examples
- Adds an explicit reasoning framework
- Requests structured output

#### Representative prompt

```text
# Time Series Forecasting Task

## Objective
Forecast time series values

## Input Sequence
0.76, 0.99, 1.36, ... <- most recent values

## Sequence Analysis
### Statistical Features:
- Mean: ...
- Overall trend (first to last): ...
- Recent trend (last 5 values): ...
- Volatility (std of differences): ...

### Pattern Recognition Hints:
- Strong upward/downward trend detected
- Low volatility (stable pattern)

## In-Context Examples
Example 1: Sequence [1, 2, 3, 4, 5] -> Next: 6
Example 2: Sequence [5, 4, 3, 2, 1] -> Next: 0
Example 3: Sequence [1, 3, 2, 4, 3] -> Next: 4.5 (oscillating pattern)
```

#### Query logic
Implemented by `PromptDesignForecasting.query_model(prompt)`

- Parses the sequence text from the prompt
- Uses only the last 3 values
- Weighted recent average:
  - weights `[1, 2, 3]`
- Trend adjustment:
  - `avg_diff = np.mean(np.diff(recent_3))`
  - `next_value = weighted_avg + avg_diff * 0.5`

#### Confidence logic
- Computes:
  - `consistency = 1.0 - std(diff(values)) / (max(values) - min(values) + 1e-6)`
- Maps to:
  - `HIGH` if `> 0.6`
  - `MEDIUM` if `> 0.3`
  - else `LOW`

#### Response parsing
- Looks for `Next predicted value:`
- Else regex fallback

### Prompt Design classification prompt logic

Implemented by `PromptDesignClassification`

#### Features extracted
- `mean`
- `std`
- `range`
- `peak_count`
- `valley_count`
- `zero_crossings`
- `avg_abs_slope`
- `autocorr_lag1`
- `smoothness`
- `reversals`
- `directional_changes`
- `variance_of_slopes`
- `max_slope`

#### How it differs from Direct Query
- More features
- Explicit class examples
- Explicit reasoning rules
- Hybrid score = heuristic class score + prototype similarity

#### Weighted scoring logic

##### Class 0: sine-like
- `smoothness * 0.4`
- `positive autocorr * 0.3`
- balanced peaks and valleys score `* 0.3`

##### Class 1: pulse/square
- normalized max slope `* 0.35`
- directional changes `* 0.35`
- low smoothness `* 0.3`

##### Class 2: sawtooth
- reversals `* 0.4`
- average absolute slope `* 0.3`
- low positive autocorrelation `* 0.3`

#### Prototype blending
- If a prototype exists:
  - compute normalized Euclidean feature distance
  - convert to similarity with `np.exp(-proto_distance)`
  - final score = `0.5 * heuristic_score + 0.5 * proto_similarity`

#### Final decision
- Class with max score wins
- Confidence based on top-2 margin:
  - `HIGH` if margin `> 0.3`
  - `MEDIUM` if margin `> 0.15`
  - else `LOW`

#### Representative prompt
The prompt includes:

- objective
- first 20 sequence values
- feature breakdown
- class descriptions
- hard-coded examples for each class
- reasoning framework
- required output format

This is materially richer than Direct Query, but still driven by local hand-coded scoring rather than an actual LLM.

## Tokenization Details

### Numeric-to-token conversion

Implemented by `TimeSeriesTokenizer`

#### Fit logic
- Flattens training data
- Uses quantile boundaries:
  - `quantiles = np.linspace(0, 1, self.n_tokens + 1)`
  - `self.boundaries = np.quantile(data_flat, quantiles)`

#### Important conclusion
- This is quantile binning
- It is adaptive to the training data distribution
- It is not fixed-width binning

#### Encoding
- `encode_value(value)` uses:
  - `np.searchsorted(self.boundaries, value, side='right') - 1`
- Token indices are clamped to `[0, n_tokens - 1]`
- Token strings are `T0`, `T1`, ..., `T{n-1}`

#### Decoding
- `decode_token(token_idx)` returns the center of the token's bin:
  - `(lower + upper) / 2`
- `decode_sequence(tokens)` decodes each token and returns a numeric sequence

### Forecasting tokenization method

Implemented by `TokenizationForecasting`

#### Training
- Fit tokenizer on training data
- Encode the full training series/window values
- Learn token-to-next-token counts in `self.transitions`
- Normalize to probabilities in `self.bigram_weights`

#### Prediction
1. Encode the input sequence to tokens
2. Take the last token as current state
3. Predict the most likely next token from the learned transition map
4. Decode that token to a numeric bin center
5. Apply smoothing:
   - `next_value = 0.7 * decoded_prediction + 0.3 * recent_avg`

#### Smoothing
- Yes, smoothing is applied in forecasting
- It is simple numeric blending with the recent average

### Classification tokenization method

Implemented by `TokenizationClassification`

#### Training
For each class:
- tokenize every training sequence
- collect:
  - token frequencies
  - bigram frequencies
  - trigram frequencies
- normalize token and bigram probabilities
- store class pattern prototype in `self.class_patterns[class_idx]`

#### Prediction
For each class:
- encode the test sequence
- compute:
  - token frequency distance
  - bigram transition penalty
- combine as:
  - `combined_distance = 0.6 * token_distance + 0.4 * bigram_distance`
- choose class with smallest distance

#### Why tokenization may help classification
- Class shapes generate distinctive recurring token patterns
- Token histograms and transitions are stable for repeated waveform families
- Discrete representation can separate waveform styles cleanly

#### Why tokenization may hurt forecasting
- Decoding returns bin centers, so numeric precision is coarse
- Continuous local dynamics are quantized away
- One-step token transitions can miss subtle amplitude changes
- Smoothing only partly compensates for discretization error

### Number of bins actually used
- `TimeSeriesTokenizer` default constructor: `10`
- `TokenizationForecasting` and `TokenizationClassification` class constructors: `20`
- `main.py` single-method tokenization path uses `20`
- `compare_methods.py` benchmark-all path uses `10`

That inconsistency matters when interpreting results.

## LSTM Architecture

### Model architecture
Implemented by `LSTMModel`

- `nn.LSTM`
  - `input_size`: inferred from last dimension of reshaped input
  - `hidden_size`: default `64`
  - `num_layers`: default `1`
  - `batch_first=True`
  - dropout only applied when `n_layers > 1`
- `nn.Linear(hidden_size, output_size)`

### Same model file for both tasks
Yes. The same `LSTMModel` and `LSTMTrainer` support both forecasting and classification.

### Output differences by task

#### Forecasting
- `output_size = 1`
- loss = `nn.MSELoss()`
- output interpreted as continuous regression value

#### Classification
- `output_size = len(np.unique(y_train))`
- loss = `nn.CrossEntropyLoss()`
- output interpreted as class logits
- final prediction is `np.argmax(...)`

### Training loop structure
Implemented by `LSTMTrainer.train()`

1. Shuffle training indices every epoch
2. Mini-batch over `X_train` and `y_train`
3. Convert numpy arrays to tensors
4. Forward pass
5. Compute task-specific loss
6. `zero_grad()`
7. `backward()`
8. `step()`
9. Append train loss
10. If validation data is provided, compute full validation loss each epoch

### Validation logic
- `validate()` runs a full forward pass on `X_val`
- In actual pipeline, `X_test` and `y_test` are passed as validation data

### Training history plots
- `outputs/plots/*_lstm_history.png`
- Produced by `TimeSeriesPlotter.plot_training_history()`
- Each line corresponds to a loss series from the returned history dict:
  - `train_loss`
  - `val_loss`

## Placeholder Modules

### `finetune_llm.py`

#### What it represents
A future real fine-tuning workflow for an LLM on time-series instruction-response pairs.

#### Already defined interface
- abstract `BaseLLMFineTuner`
  - `fit()`
  - `predict()`
  - `get_training_info()`
- concrete `LLMFineTunerPlaceholder`
- convenience factory `create_finetuner()`

#### Current behavior
- `fit()` stores parameters and prints placeholder messages
- `predict()` returns random values:
  - random floats for forecasting
  - random class IDs for classification

#### Future architecture suggested
- formatting data to prompt/completion pairs
- uploading data to an API
- starting fine-tuning jobs
- storing a fine-tuned model ID
- parsing real model responses

### `model_integration.py`

#### What it represents
A future hybrid architecture that combines a classical encoder with LLM-derived features.

#### Already defined interface
- abstract `BaseHybridModel`
  - `fit()`
  - `predict()`
  - `get_architecture_info()`
- concrete `HybridModelPlaceholder`
- convenience factory `create_hybrid_model()`

#### Current behavior
- `fit()` only stores training metadata and prints placeholder messages
- `predict()` returns random values
- helper methods simulate:
  - encoder features
  - random LLM embeddings
  - feature fusion

#### Future architecture suggested

```text
Input sequence
-> classical encoder (LSTM/GRU/etc.)
-> LLM embedding branch
-> fusion layer
-> output head
-> prediction
```

## Main Pipeline

### End-to-end flow in `src/main.py`

```text
CLI arguments / optional config
-> logger initialization
-> optional synthetic data generation
-> DataLoader.load()
-> preprocessing (windowing, split, normalization)
-> selected method runner
-> training or heuristic inference
-> metric computation
-> save plots / tables / checkpoint
```

### Exact flow details

#### 1. How task and method are chosen
- CLI options:
  - `--task`
  - `--method`
  - `--epochs`
  - `--input-length`
  - `--batch-size`
  - `--generate-data`
  - `--save-plots`
  - `--verbose`
  - `--config`

#### 2. How config is loaded
- `load_config(args.config.replace('.yaml', ''))`
- returns a `Config` object

#### Important config caveat
The main script reads only top-level keys:
- `task`
- `method`
- `epochs`
- `input_length`
- `batch_size`

But the YAML files mostly store these settings nested under sections like:
- `data.input_length`
- `lstm.epochs`

So most nested config values are not actually applied by `main.py` as written.

#### 3. How data is loaded/generated
- `DataLoader(task=task).load(input_length=input_length)`
- if files missing:
  - `generate_and_save_demo_data()`

#### 4. How preprocessing is applied
- Forecasting:
  - sliding windows
  - chronological split
  - normalization
- Classification:
  - take first `window_length` values per sequence
  - chronological split
  - normalization of input values only

#### 5. How chosen method is initialized
- LSTM:
  - `LSTMModel(...)`
  - `LSTMTrainer(...)`
- Direct Query:
  - `DirectQueryForecasting()` or `DirectQueryClassification(...)`
- Prompt Design:
  - `PromptDesignForecasting()` or `PromptDesignClassification(...)`
- Tokenization:
  - `TokenizationForecasting(...)` or `TokenizationClassification(...)`
- Placeholders:
  - factory functions from placeholder modules

#### 6. How training or inference happens

##### LSTM
- Trains with `trainer.train(...)`
- Predicts with `trainer.predict(...)`

##### Direct Query / Prompt Design
- No gradient training
- Forecasting calls `predict_batch()`
- Classification single-run path first calls `fit()` to learn prototypes, then `predict_batch()`

##### Tokenization
- Calls `fit()` on training data
- Then `predict_batch()`

##### Placeholders
- `fit()` stores metadata only
- `predict()` returns random outputs

#### 7. How evaluation is run
- `compute_metrics(y_test, y_pred, task=task)`
- Forecasting metrics:
  - `mae`, `rmse`, `mse`, `mape`
- Classification metrics:
  - `accuracy`, `precision`, `recall`, `f1`

#### 8. How plots and metrics are saved

##### Single-method path
- `_save_single_run_outputs(...)`
- saves:
  - plot PNG
  - per-method JSON metrics
  - per-method CSV metrics
  - LSTM history plot if available

##### Benchmark-all path
- `run_benchmark(...)`
- saves:
  - comparison CSV/JSON
  - per-method plots
  - comparison bar chart

### Beginner-friendly architecture summary
This project first creates or loads simple synthetic time-series data. It then reshapes that data into the form needed for a chosen task. After that, it runs one of several competing methods: a normal neural network baseline, prompt-style heuristics that imitate LLM use, or a token-based pattern method. Finally, it measures performance, saves figures, and writes metrics to output files.

## Output Interpretation

### What plots are generated

#### Forecasting plots
- `forecasting_lstm.png`
- `forecasting_direct_query.png`
- `forecasting_prompt_design.png`
- `forecasting_tokenization.png`
- `forecasting_comparison.png`
- `forecasting_lstm_history.png`

#### Classification plots
- `classification_lstm.png`
- `classification_direct_query.png`
- `classification_prompt_design.png`
- `classification_tokenization.png`
- `classification_lstm_history.png`

### What each plot means

#### Forecasting method plot
- Generated by `plot_forecasting_results()`
- overlays true values and predicted values across test samples
- helps visualize prediction error over the test windows

#### Classification method plot
- Generated by `plot_confusion_matrix()`
- heatmap of true class vs predicted class counts
- diagonal dominance means better classification

#### Training history plot
- Generated by `plot_training_history()`
- shows train loss and validation loss over epochs
- only available for LSTM because it has a training loop

#### Comparison plot
- Generated by `plot_method_comparison()`
- forecasting uses `mae`
- classification would use `accuracy`
- bar chart comparing methods on one summary metric

### What metrics files are generated

#### Per-method single-run files
- `outputs/tables/{task}_{method}_metrics.json`
- `outputs/tables/{task}_{method}_metrics.csv`

#### Benchmark comparison files
- `outputs/tables/forecasting_results.csv`
- `outputs/tables/forecasting_results.json`

Important observed repository fact:
- aggregated `classification_results.csv/json` are not currently present in `outputs/tables/`
- only per-method classification metric files are present

### What tables are generated

#### CSV
- easy spreadsheet-friendly metric tables

#### JSON
- structured metric objects for programmatic inspection

### Which outputs belong to which task

#### Classification
- confusion-matrix PNGs
- `classification_*_metrics.csv/json`
- `classification_lstm_history.png`

#### Forecasting
- line plots of true vs predicted values
- `forecasting_*_metrics.csv/json`
- `forecasting_results.csv/json`
- `forecasting_comparison.png`
- `forecasting_lstm_history.png`

### Existing saved metric examples in the repository

#### Forecasting benchmark table
`outputs/tables/forecasting_results.csv` contains:

| Method | MAE | RMSE | MSE | MAPE | Time |
|---|---:|---:|---:|---:|---:|
| lstm | 0.0348 | 0.0404 | 0.00163 | 7.3537 | 7.59s |
| direct_query | 0.0286 | 0.0352 | 0.00124 | 5.7113 | 0.00s |
| prompt_design | 0.0319 | 0.0377 | 0.00142 | 6.1126 | 0.02s |
| tokenization | 0.0448 | 0.0587 | 0.00344 | 7.5498 | 0.15s |

#### Classification per-method metric files currently present
- `classification_lstm_metrics.json`: perfect metrics in the saved artifact
- `classification_direct_query_metrics.json`: accuracy `0.97`
- `classification_prompt_design_metrics.json`: accuracy `0.77`
- `classification_tokenization_metrics.json`: perfect metrics in the saved artifact

These are observed output artifacts, not theoretical expectations.

## Important Implementation Notes

### 1. The “LLM” methods are heuristic simulators
The project is architected around LLM-style prompting, but the current implementations do not call OpenAI, Anthropic, or any other external model. They are local heuristics with prompt builders and response parsers.

### 2. Classification methods learn prototypes only on some execution paths
In `main.py` single-method execution:
- `DirectQueryClassification.fit(X_train, y_train)` is called
- `PromptDesignClassification.fit(X_train, y_train)` is called

In `src/evaluation/compare_methods.py` benchmark-all execution:
- `run_direct_query()` for classification does not call `fit()`
- `run_prompt_design()` for classification does not call `fit()`

So the benchmark-all classification path would behave differently from the single-method path.

### 3. Token counts differ by execution path
- `main.py` single tokenization run uses `n_tokens=20`
- `compare_methods.py` benchmark-all tokenization run uses `n_tokens=10`

So tokenization results are not strictly identical across those paths.

### 4. Config integration is incomplete
The YAML files are nested, but `main.py` reads only top-level keys. As a result, most config settings in the YAML files are documentation/intention rather than active runtime controls.

### 5. “Processed” data is only lightly processed
The `.npy` files in `data/processed/` are not train/test windows. They are saved synthetic arrays before task-specific preprocessing. The true supervised samples are created later in memory by `DataLoader`.

## Presentation-Ready Summary

### Problem statement
The project investigates how different time-series modeling strategies compare on controlled synthetic data, especially methods inspired by LLM prompting and tokenization versus a standard neural baseline.

### What was built
- A synthetic data generator for forecasting and classification
- A preprocessing pipeline for windowing, splitting, and normalization
- A PyTorch LSTM baseline
- Three LLM-inspired offline methods:
  - direct textual-query simulation
  - structured prompt design
  - tokenized time-series pattern modeling
- Evaluation, plotting, logging, and output saving utilities

### Tasks supported
- One-step forecasting
- Sequence classification into three waveform families

### Methods compared

| Method | Status | Real model? | Trained? | LLM-inspired? |
|---|---|---:|---:|---:|
| LSTM | Implemented | Yes | Yes | No |
| Direct Query | Implemented | No, heuristic | No for forecasting, prototype fit for classification | Yes |
| Prompt Design | Implemented | No, heuristic | No for forecasting, prototype fit for classification | Yes |
| Tokenization | Implemented | Pattern model | Yes, learns transitions/patterns | Partly |
| Fine-tune LLM | Placeholder | No | No | Intended yes |
| Model Integration | Placeholder | No | No | Intended yes |

### Data generation summary
- Forecasting data is one 1000-step series combining trend, three seasonal components, momentum, and Gaussian noise.
- Classification data is 500 sequences of length 50 across three classes:
  - smooth sinusoid
  - pulse/square-like waveform
  - sawtooth/triangular-like waveform
- Each classification sample also varies in amplitude, phase, trend slope, and noise.

### Pipeline summary

```text
Config / CLI
-> generate or load synthetic arrays
-> create forecasting windows or classification sequences
-> split train/test
-> normalize
-> run selected method
-> compute metrics
-> save plots, tables, logs, checkpoint
```

### Architecture summary
- The system is modular by subsystem:
  - preprocessing
  - methods
  - evaluation
  - utilities
- The current LLM-style methods are abstraction-compatible with future real APIs, but today they are entirely local heuristics.

### File-level summary

| File | Short summary |
|---|---|
| `src/main.py` | Main orchestration and CLI |
| `src/preprocessing/synthetic_data.py` | Synthetic dataset generation |
| `src/preprocessing/loader.py` | Load, split, normalize, and prepare data |
| `src/preprocessing/windowing.py` | Turn sequences into supervised inputs/targets |
| `src/preprocessing/normalize.py` | Min-max / z-score scaling |
| `src/baselines/lstm.py` | Real trainable neural baseline |
| `src/methods/direct_query.py` | Basic prompt-style heuristic methods |
| `src/methods/prompt_design.py` | Richer prompt-style heuristic methods |
| `src/methods/tokenization.py` | Quantile-bin token approach |
| `src/methods/finetune_llm.py` | Fine-tuning placeholder scaffold |
| `src/methods/model_integration.py` | Hybrid-model placeholder scaffold |
| `src/evaluation/metrics.py` | Task metrics |
| `src/evaluation/plots.py` | Visualization |
| `src/evaluation/compare_methods.py` | Run-all benchmark logic |
| `src/utils/config.py` | YAML loading |
| `src/utils/convert_npy_to_csv.py` | Inspection-friendly CSV export |

### Key technical insights
- The repository is best understood as a benchmarking scaffold with one real neural model and several local LLM-inspired baselines.
- The saved `.npy` files are synthetic source arrays, not final model-ready tensors.
- The strongest “LLM-like” behavior is in prompt construction and response parsing, not in actual model calls.
- Tokenization is a true discrete representation method and is more structurally different from the prompt heuristics than its name alone suggests.
- The placeholder modules clearly define where future real LLM fine-tuning and hybrid integration would attach.

### Fully implemented vs placeholder

#### Fully implemented
- synthetic data generation
- preprocessing
- evaluation
- plotting
- logging
- LSTM baseline
- Direct Query
- Prompt Design
- Tokenization

#### Placeholder only
- Fine-tuning with a real LLM
- Hybrid encoder + LLM integration

## Final Bottom Line
This project is a compact offline benchmark for synthetic time-series forecasting and classification. Its core contribution is not a real production LLM integration; it is a clean comparative framework that contrasts a standard LSTM with three LLM-inspired local methods built around prompt construction, feature heuristics, and tokenization. The code is organized well enough to serve both as a teaching framework and as a starting point for adding real LLM APIs later.
