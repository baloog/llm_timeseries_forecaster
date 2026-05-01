# LLM Time Series Benchmark

LLM Time Series Benchmark is a Python project for comparing traditional neural models and LLM-inspired methods on time-series forecasting and classification.

The project benchmarks:

- LSTM neural networks
- Transformer and attention-based models
- Direct Query heuristic method
- Prompt Design heuristic method
- Tokenization / symbolic pattern method

Important note: the LLM-style methods in this repository are simulated, prompt-inspired, heuristic-based methods. They do not call OpenAI, Anthropic, or any other real LLM API in the current implementation. The code is designed as an offline benchmark and as a foundation for future real LLM integration.

## Project Overview

Time-series data appears in weather, electricity demand, finance, sensors, healthcare, and many other domains. The goal of this project is to test how different modeling styles behave when they are asked to:

- Forecast the next value in a sequence.
- Classify a complete sequence into a waveform or behavior class.
- Compare clean synthetic data against noisier real-world weather and electricity data.
- Study which parts of a sequence matter using SHAP and Transformer attention.

The project is beginner-friendly but still broad: it includes data generation, preprocessing, multiple modeling approaches, evaluation metrics, plots, saved predictions, logs, and result tables.

## Problem Statement

Time-series forecasting and classification matter because many real systems change over time. A model may need to predict tomorrow's electricity usage, detect a pattern in weather behavior, or classify a sensor signal.

This project investigates three main questions:

- Can LLM-inspired methods handle structured time-series data when values are converted into text-like prompts or symbolic tokens?
- How do these methods compare with neural sequence models such as LSTM and Transformer?
- What changes when the data moves from clean synthetic waveforms to real weather and electricity data?

## Dataset

### Synthetic Forecasting Data

The synthetic forecasting dataset is one continuous time series saved as:

- `data/processed/forecasting_data.npy`

It contains trend, multiple seasonal waves, momentum, and noise. The forecasting task converts this series into sliding windows, where a recent history window is used to predict the next value.

### Synthetic Waveform Classification Data

The synthetic classification dataset contains 500 sequences of length 50. Each sequence belongs to one of three waveform families:

- Class 0: smooth sinusoid-like sequences
- Class 1: square or pulse-like sequences
- Class 2: sawtooth or triangular-like sequences

Important files:

- `data/processed/classification_data.npy`
- `data/processed/classification_labels.npy`
- `data/processed/real_classification_data.npy`
- `data/processed/real_classification_labels.npy`

### Real Weather and Electricity Data

The real-world extension uses weather plus electricity-consumption data. It is more difficult than the synthetic data because it has real variability, noise, and weaker class separation.

Important files:

- `data/raw/electricity_consumption_based_weather_dataset.csv`
- `data/processed/real_cleaned_weather_electricity.csv`
- `data/processed/real_forecasting_data.npy`
- `data/processed/real_forecasting_targets.npy`
- `data/processed/real_classification_data.npy`
- `data/processed/real_classification_labels.npy`

The real forecasting task predicts electricity consumption from multivariate weather/electricity windows. The real classification task groups consumption into low, medium, and high classes.

## Folder Structure

```text
llm_timeseries_benchmark/
|-- configs/                         # YAML configuration files
|-- data/
|   |-- raw/                         # Original real dataset files
|   |-- processed/                   # Generated and cleaned .npy/.csv datasets
|   |-- splits/                      # Reserved for split artifacts
|-- src/
|   |-- baselines/                   # LSTM baseline
|   |-- comparison_experiments/      # LSTM vs attention Transformer experiments
|   |-- evaluation/                  # Metrics, plots, SHAP analysis, comparisons
|   |-- experiments/                 # Prompt experiment scripts
|   |-- methods/                     # Direct Query, Prompt Design, Tokenization, placeholders
|   |-- methods_improved/            # Improved prompt-method experiments
|   |-- preprocessing/               # Data loading, normalization, windowing, real-data prep
|   |-- standardized_pipeline/       # Standardized synthetic train/val/test pipeline
|   |-- transformer_experiments/     # Synthetic Transformer experiments
|   |-- utils/                       # Config, logging, helper utilities
|   |-- visualization/               # Dataset and output-report visualization scripts
|   |-- main.py                      # Main CLI entry point
|   |-- run_real_weather_benchmark.py
|-- outputs/
|   |-- checkpoints/                 # Saved model checkpoints
|   |-- logs/                        # Root benchmark logs
|   |-- plots/                       # Original synthetic benchmark plots
|   |-- real_weather/                # Real weather/electricity results
|   |-- shap/                        # SHAP interpretability artifacts
|   |-- tables/                      # Root benchmark metric tables
|   |-- attention_lstm_transformer_comparison/
|   |-- improved_prompt_methods/
|   |-- prompt_experiments_synthetic/
|   |-- standardized_synthetic_pipeline/
|   |-- synthetic_data_visualization/
|   |-- transformer_synthetic/
|-- PROJECT_DOCUMENTATION.md
|-- PROJECT_UNDERSTANDING_REPORT.md
|-- requirements.txt
|-- README.md
```

## Methodology

### LSTM

An LSTM, or Long Short-Term Memory network, is a neural network designed for sequences. It keeps a memory of previous time steps, which makes it useful for time-series data.

In this project, the LSTM is used for:

- Forecasting: predict the next numeric value from a window of past values.
- Classification: read a full sequence and predict its class label.

The LSTM is the main traditional neural baseline.

### Transformer / Attention Model

A Transformer uses attention to decide which time steps in a sequence should matter most. Instead of processing the sequence only step by step like an LSTM, attention can compare different positions directly.

This project includes Transformer experiments on synthetic data and a dedicated LSTM vs Transformer comparison. Attention visualizations are saved under `outputs/attention_lstm_transformer_comparison/attention/`.

### Direct Query

Direct Query is a simple prompt-inspired heuristic. It imitates the idea of asking a model to reason about a sequence, but the current implementation uses local rules rather than a real LLM.

For forecasting, it looks at recent values and trend behavior. For classification, it uses pattern similarity and prototype-like logic.

### Prompt Design

Prompt Design adds more structured prompt-style logic, including ideas similar to:

- Zero-shot prompting
- Few-shot prompting
- Chain-of-thought style reasoning
- Feature summaries and class descriptions

The project also tests improved prompt variants. These methods are interpretable because their rules are easy to inspect, but their performance is less consistent than LSTM or tokenization.

### Tokenization

Tokenization converts numeric time-series values into symbolic tokens such as bins or pattern categories. This makes the sequence more text-like and allows the method to compare token frequencies, transitions, and patterns.

Tokenization performed very strongly on clean synthetic classification because each waveform class has a distinct pattern. It was weaker for forecasting because converting continuous values into discrete bins loses numeric precision.

## Experimental Setup

### Classification Task

The classification task predicts a class label for an input sequence. For synthetic data, the classes are waveform families. For real data, the classes represent consumption levels.

Metrics:

- Accuracy: percentage of correct predictions.
- Precision: how reliable predicted classes are.
- Recall: how many true class examples were found.
- F1-score: balance between precision and recall.

### Forecasting Task

The forecasting task predicts a future numeric value from recent time steps.

Metrics:

- MAE: average absolute prediction error. Lower is better.
- RMSE: root mean squared error. Lower is better and penalizes large errors more.
- MSE: mean squared error. Lower is better.
- MAPE: percentage-style error. Lower is better.

### Synthetic Experiments

Synthetic experiments are useful because the data patterns are controlled and easy to visualize. They show whether each method can learn clean waveform or forecasting behavior.

### Real-World Experiments

The real-weather experiments test the same modeling ideas on a more realistic dataset. Performance is lower because real-world data contains more noise and less separable patterns.

## Results

### Synthetic Classification Results

Saved source files: `outputs/tables/classification_*_metrics.csv`

| Method | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| LSTM | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Tokenization | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Direct Query | 0.9700 | 0.9702 | 0.9700 | 0.9700 |
| Prompt Design | 0.7700 | 0.8173 | 0.7700 | 0.7766 |

Interpretation: LSTM and Tokenization perfectly classified the saved synthetic test set. Direct Query was also strong, while Prompt Design struggled more. This suggests the synthetic waveform classes are clean enough for learned sequence models and token-pattern matching.

### Synthetic Forecasting Results

Saved source files: `outputs/tables/forecasting_*_metrics.csv`

| Method | MAE | RMSE | MSE | MAPE |
|---|---:|---:|---:|---:|
| LSTM | 0.0239 | 0.0296 | 0.0009 | 5.0918 |
| Direct Query | 0.0286 | 0.0352 | 0.0012 | 5.7113 |
| Prompt Design | 0.0319 | 0.0377 | 0.0014 | 6.1126 |
| Tokenization | 0.0402 | 0.0478 | 0.0023 | 7.6472 |

Interpretation: lower forecasting error is better. In the saved per-method outputs, LSTM has the lowest MAE and RMSE, making it the strongest synthetic forecasting method. Direct Query is surprisingly competitive despite being a simple heuristic.

The aggregate benchmark table in `outputs/tables/forecasting_results.csv` records a separate run where Direct Query had the lowest MAE:

| Method | MAE | RMSE | MSE | MAPE | Runtime Seconds |
|---|---:|---:|---:|---:|---:|
| LSTM | 0.0348 | 0.0404 | 0.0016 | 7.3537 | 7.5942 |
| Direct Query | 0.0286 | 0.0352 | 0.0012 | 5.7113 | 0.0049 |
| Prompt Design | 0.0319 | 0.0377 | 0.0014 | 6.1126 | 0.0215 |
| Tokenization | 0.0448 | 0.0587 | 0.0034 | 7.5498 | 0.1522 |

Interpretation: the aggregate table is useful for comparing speed and a saved benchmark run. The Direct Query heuristic is extremely fast because it does not train a neural model.

### Prompt-Only Synthetic Experiments

Saved source files: `outputs/prompt_experiments_synthetic/tables/*.csv`

| Prompt Strategy | Forecasting MAE | Forecasting RMSE | Classification Accuracy | Classification F1 |
|---|---:|---:|---:|---:|
| Zero-shot | 0.1864 | 0.2250 | 0.5300 | 0.4340 |
| Few-shot | 0.4748 | 0.5420 | 0.5300 | 0.4340 |
| Chain-of-thought | 0.1448 | 0.1794 | 0.3400 | 0.2223 |

Interpretation: chain-of-thought style logic improved forecasting among these prompt-only variants, but classification remained weak. The prompt-style methods are readable and useful for experimentation, but they are not as reliable as LSTM or tokenization on this benchmark.

### Improved Prompt Methods

Saved source files: `outputs/improved_prompt_methods/tables/*.csv`

| Improved Prompt Variant | Forecasting MAE | Classification Accuracy |
|---|---:|---:|
| Improved zero-shot | 0.3740 | 0.3500 |
| Improved few-shot | 0.5319 | 0.1700 |
| Improved chain-of-thought | 0.2818 | 0.1600 |

Interpretation: the improved prompt methods did not solve the main weakness of prompt-style classification. They remain useful for studying interpretable heuristic reasoning, but the saved results show clear limitations.

### Transformer Results

Saved source files:

- `outputs/transformer_synthetic/tables/transformer_forecasting_results.csv`
- `outputs/transformer_synthetic/tables/transformer_classification_results.csv`
- `outputs/attention_lstm_transformer_comparison/tables/*.csv`

| Experiment | Model | Forecasting MAE | Forecasting RMSE | Classification Accuracy | Classification F1 |
|---|---|---:|---:|---:|---:|
| Transformer synthetic | Transformer | 0.2018 | 0.2452 | 1.0000 | 1.0000 |
| Attention comparison | LSTM | 0.1884 | 0.2302 | 0.6667 | 0.6588 |
| Attention comparison | Transformer | 0.2018 | 0.2452 | 1.0000 | 1.0000 |

Interpretation: the Transformer reached perfect synthetic classification in the saved attention comparison, but LSTM had lower forecasting error in that same comparison. This shows that attention can be powerful for separable sequence classes, while LSTM remains highly competitive for numeric forecasting.

### Real Weather and Electricity Results

Saved source files: `outputs/real_weather/tables/*.csv`

#### Real Forecasting

| Method | MAE | RMSE | MSE | MAPE |
|---|---:|---:|---:|---:|
| Prompt Design | 0.0599 | 0.0856 | 0.0073 | 33.2493 |
| LSTM | 0.0775 | 0.1011 | 0.0102 | 52.6137 |
| Tokenization | 0.0842 | 0.1202 | 0.0144 | 40.5584 |
| Direct Query | 0.1080 | 0.1479 | 0.0219 | 50.5483 |

Interpretation: on the saved real-weather forecasting run, Prompt Design has the lowest MAE. This differs from the synthetic setting and shows that simple heuristics can sometimes fit a specific real-data setup, although the errors are larger and less stable than on synthetic data.

#### Real Classification

| Method | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| LSTM | 0.6029 | 0.6058 | 0.6029 | 0.6021 |
| Tokenization | 0.5126 | 0.5147 | 0.5126 | 0.5129 |
| Prompt Design | 0.3718 | 0.2443 | 0.3718 | 0.2396 |
| Direct Query | 0.2708 | 0.2845 | 0.2708 | 0.2552 |

Interpretation: real classification is much harder than synthetic classification. LSTM performs best, but the accuracy is far below the perfect synthetic results. This supports the main limitation: clean synthetic data can overstate performance.

## Visualizations

Only selected high-value plots are embedded here. More figures are available throughout `outputs/`.

### Synthetic Class Mean Patterns

![Synthetic Class Mean Patterns](outputs/synthetic_data_visualization/plots/class_mean_patterns.png)

This plot shows the average waveform for each synthetic class. The clear separation between class shapes explains why LSTM and Tokenization can reach very high classification accuracy.

### Forecasting Window and Target

![Forecasting Input vs Target](outputs/synthetic_data_visualization/plots/forecasting_input_vs_target.png)

This plot shows how forecasting examples are created: a sequence window is used as input, and the next value is used as the target.

### Synthetic Forecasting Comparison

![Synthetic Forecasting Comparison](outputs/plots/forecasting_comparison.png)

This chart compares forecasting methods on the original synthetic benchmark. Lower error indicates better next-step prediction.

### LSTM Synthetic Forecasting

![LSTM Synthetic Forecasting](outputs/plots/forecasting_lstm.png)

This plot compares predicted values against actual target values for the LSTM. Close overlap means the model is following the signal well.

### Tokenization Synthetic Classification

![Tokenization Synthetic Classification](outputs/plots/classification_tokenization.png)

This confusion matrix shows the tokenization method's classification behavior. A strong diagonal means most examples are classified correctly.

### Prompt Strategy Forecasting Comparison

![Prompt Forecasting MAE Comparison](outputs/prompt_experiments_synthetic/plots/prompt_forecasting_mae_comparison.png)

This plot compares zero-shot, few-shot, and chain-of-thought prompt-inspired forecasting strategies. It shows that prompt design choices can change performance substantially.

### Transformer Classification Confusion Matrix

![Transformer Classification Confusion Matrix](outputs/transformer_synthetic/plots/transformer_classification_confusion_matrix.png)

This plot shows the Transformer's synthetic classification results. The saved metrics show perfect classification accuracy for this experiment.

### Real Weather Forecasting

![Real Weather Prompt Design Forecasting](outputs/real_weather/plots/real_forecasting_prompt_design_actual_vs_predicted.png)

This plot compares real electricity-consumption targets against Prompt Design predictions. The real signal is noisier than the synthetic signal, so prediction is more difficult.

### Real Weather Classification

![Real Weather LSTM Classification](outputs/real_weather/plots/real_classification_lstm_confusion_matrix.png)

This confusion matrix shows LSTM performance on real classification. The off-diagonal errors show that real classes are less separable than synthetic waveform classes.

## SHAP Interpretability

SHAP explains model predictions by estimating how much each input feature contributes to a decision. In this project, SHAP is used on synthetic classification to identify influential time steps.

Saved SHAP files:

- `outputs/shap/synthetic/shap_summary_bar.png`
- `outputs/shap/synthetic/shap_summary_dot.png`
- `outputs/shap/synthetic/shap_top_features.csv`
- `outputs/shap/synthetic/shap_model_metrics.csv`

The saved SHAP model metrics show perfect synthetic classification performance:

| Accuracy | Precision | Recall | F1-score |
|---:|---:|---:|---:|
| 1.0000 | 1.0000 | 1.0000 | 1.0000 |

Top SHAP timesteps from `shap_top_features.csv` include:

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | timestep_t-48 | 0.0220 |
| 2 | timestep_t-5 | 0.0217 |
| 3 | timestep_t-4 | 0.0197 |
| 4 | timestep_t-23 | 0.0196 |
| 5 | timestep_t-46 | 0.0183 |

### SHAP Summary Bar Plot

![SHAP Summary Bar](outputs/shap/synthetic/shap_summary_bar.png)

This plot ranks time steps by global importance. Higher bars mean the model relied more on those positions.

### SHAP Summary Dot Plot

![SHAP Summary Dot](outputs/shap/synthetic/shap_summary_dot.png)

This plot shows how feature values at important time steps influence predictions across samples.

## Attention Visualization

Attention helps explain which parts of a sequence the Transformer focused on. If a time step receives high attention, the model treated it as more important for the prediction.

The saved attention report shows that the synthetic Transformer classifier reached 100% test accuracy on the standardized synthetic split. The strongest classwise attention peaks were near the end of the 50-step sequence:

| Class | Peak Timestep | Attention Importance |
|---:|---:|---:|
| 0 | 46 | 0.0379 |
| 1 | 47 | 0.0381 |
| 2 | 46 | 0.0725 |

Interpretation: the Transformer often focused on late-sequence positions, while still using broader waveform structure. This supports the idea that attention helped the model identify class-specific temporal patterns.

### Classification Attention Heatmap

![Classification Attention Heatmap](outputs/attention_lstm_transformer_comparison/attention/classification_average_attention_heatmap.png)

This heatmap summarizes attention across classification sequences. It helps identify which time positions the Transformer used to separate waveform classes.

### Classwise Attention Importance

![Classwise Attention Importance](outputs/attention_lstm_transformer_comparison/attention/classwise_attention_importance.png)

This plot shows that different classes can depend on different regions of the sequence.

### Forecasting Attention Importance

![Forecasting Attention Importance](outputs/attention_lstm_transformer_comparison/attention/forecasting_timestep_attention_importance.png)

This plot shows which input time steps received attention during forecasting. It provides a window into how the Transformer used sequence history.

## Key Findings

- LSTM was the strongest saved per-method synthetic forecasting model.
- Tokenization and LSTM performed extremely well on clean synthetic classification.
- Direct Query was fast and surprisingly strong for synthetic forecasting.
- Prompt Design was interpretable but weaker and inconsistent across tasks.
- Transformer attention performed extremely well for synthetic classification.
- Synthetic data was easier and more separable than real-world data.
- Real-world weather/electricity data introduced noise and reduced classification performance.
- SHAP and attention visualizations improved understanding of model behavior.

## Limitations

- The LLM-style methods are simulated heuristics, not real API-based LLM calls.
- Synthetic data may be too clean and separable.
- Prompt-based methods struggled on classification.
- Real-world data reduced model performance, especially for classification.
- More real-world datasets are needed for stronger generalization claims.
- `finetune_llm.py` and `model_integration.py` are placeholder scaffolds, not complete real LLM systems.
- A noisy non-project artifact folder exists under `outputs/improved_prompt_methods/plots/Documents/`; it is not part of the benchmark documentation.

## Future Work

- Add real LLM API-based reasoning.
- Add fine-tuned LLMs for time-series tasks.
- Add more real-world datasets.
- Add hybrid LSTM + LLM or Transformer + LLM models.
- Improve prompt design using structured temporal summaries.
- Add richer interpretability methods beyond SHAP and attention.
- Add uncertainty estimates for forecasting.
- Clean unrelated artifacts from the output tree.

## How to Run the Project

### 1. Clone the repository

```bash
git clone <repository-url>
cd llm_timeseries_benchmark
```

### 2. Create and activate a virtual environment

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

On macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install requirements

```bash
pip install -r requirements.txt
```

The current `requirements.txt` includes:

- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- PyYAML
- PyTorch
- Seaborn

SHAP analysis artifacts are present in `outputs/shap/`, but `shap` is not listed in the current `requirements.txt`. Install it separately only if you plan to rerun the SHAP script.

### 4. Generate synthetic data

```bash
python src/main.py --generate-data
```

This writes synthetic arrays into `data/processed/`.

### 5. Run baseline synthetic benchmarks

Forecasting:

```bash
python src/main.py --task forecasting --method all --save-plots --verbose
```

Classification:

```bash
python src/main.py --task classification --method all --save-plots --verbose
```

Run a single method:

```bash
python src/main.py --task forecasting --method lstm --epochs 50
python src/main.py --task classification --method tokenization --input-length 50
python src/main.py --task forecasting --method direct_query
python src/main.py --task classification --method prompt_design
```

### 6. Run real weather preprocessing and benchmark

The real dataset should exist at `data/raw/electricity_consumption_based_weather_dataset.csv`.

```bash
python src/preprocessing/real_weather_electricity.py
python src/run_real_weather_benchmark.py
```

Real-weather outputs are saved in `outputs/real_weather/`.

### 7. Run additional experiment scripts

```bash
python src/visualization/visualize_synthetic_data.py
python src/standardized_pipeline/standardize_synthetic_dataset.py
python src/transformer_experiments/run_synthetic_transformer.py
python src/comparison_experiments/run_attention_and_comparison.py
python src/experiments/synthetic_prompt_experiments.py
python src/methods_improved/run_improved_prompt_benchmark.py
python src/evaluation/synthetic_shap_analysis.py
python src/visualization/generate_outputs_report.py
```

Outputs are saved under task-specific folders in `outputs/`.

## Command-Line Options

`src/main.py` supports:

```bash
python src/main.py --task forecasting --method lstm --epochs 50 --input-length 10
```

Useful options:

| Option | Meaning |
|---|---|
| `--task forecasting` | Run forecasting task |
| `--task classification` | Run classification task |
| `--method lstm` | Run LSTM |
| `--method direct_query` | Run Direct Query heuristic |
| `--method prompt_design` | Run Prompt Design heuristic |
| `--method tokenization` | Run Tokenization method |
| `--method all` | Run all implemented baseline methods |
| `--epochs 50` | Set LSTM training epochs |
| `--input-length 10` | Set input window length |
| `--generate-data` | Generate synthetic data |
| `--save-plots` | Save visualizations |
| `--verbose` | Print more detailed output |
| `--config configs/forecasting.yaml` | Load a config file |

## Outputs

The project saves:

- Metric tables as CSV and JSON files.
- Forecasting prediction plots.
- Classification confusion matrices.
- Training-history curves.
- Prediction CSV files.
- Model checkpoints.
- Logs.
- SHAP plots.
- Attention heatmaps.

Common output locations:

- `outputs/tables/`
- `outputs/plots/`
- `outputs/checkpoints/`
- `outputs/logs/`
- `outputs/real_weather/`
- `outputs/shap/`
- `outputs/attention_lstm_transformer_comparison/`

## Troubleshooting

### `ModuleNotFoundError: No module named 'matplotlib'`

Install the dependencies:

```bash
pip install -r requirements.txt
```

The checked-in `benchmark_output.log` shows this error from a previous real-weather benchmark attempt, so dependency installation is required before rerunning that script.

### Import errors when running scripts

Run commands from the repository root:

```bash
cd llm_timeseries_benchmark
python src/main.py --task forecasting --method lstm
```

### Missing synthetic data

Generate it first:

```bash
python src/main.py --generate-data
```

### Missing real-weather data

Make sure the raw CSV exists:

```text
data/raw/electricity_consumption_based_weather_dataset.csv
```

Then run:

```bash
python src/preprocessing/real_weather_electricity.py
```

## Conclusion

This project successfully builds a full benchmark for comparing neural sequence models and LLM-inspired methods on time-series forecasting and classification.

The strongest overall pattern is that trained sequence models remain reliable: LSTM performs very well for forecasting, and Transformer attention performs strongly for synthetic classification. Tokenization is highly effective when the classification patterns are clean and symbolic structure is easy to capture. Prompt-inspired methods are useful for interpretability and experimentation, but the saved results show that they need stronger real LLM integration before they can be treated as robust LLM-based time-series methods.

Overall, the repository provides a strong foundation for future LLM + time-series research, especially for adding real LLM APIs, fine-tuning workflows, hybrid neural-symbolic models, and deeper interpretability analysis.
