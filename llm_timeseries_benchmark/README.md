# LLM Time Series Benchmark Framework

A comprehensive, modular Python framework for benchmarking multiple LLM-based approaches for time-series tasks. Inspired by the paper "Empowering Time Series Analysis with Large Language Models: A Survey".

## Overview

This project implements a unified benchmarking framework that compares:
- **Classical Baselines**: LSTM neural networks
- **LLM-Based Methods**: Direct Query, Prompt Design, Tokenization
- **Advanced Methods**: Fine-tuning and Hybrid Model Integration (placeholders for future extension)

The framework supports both **forecasting** and **classification** tasks with synthetic datasets for immediate offline experimentation.

## Features

✅ **Multiple Methods**: LSTM, Direct Query, Prompt Design, Tokenization
✅ **Two Task Types**: Time Series Forecasting and Classification
✅ **Modular Architecture**: Easy to extend with new methods
✅ **Synthetic Data**: Generate demo datasets offline
✅ **Comprehensive Evaluation**: Automatic metrics and visualization
✅ **Configuration-Based**: YAML configs for different tasks
✅ **Beginner-Friendly**: Clean code, detailed documentation, inline comments
✅ **Production-Ready**: Proper error handling, logging, and structured organization

## Project Structure

```
llm_timeseries_benchmark/
│
├── data/
│   ├── raw/              # Raw input data (not included)
│   ├── processed/        # Generated synthetic datasets
│   └── splits/           # Train/test splits
│
├── configs/
│   ├── default.yaml      # Default configuration
│   ├── forecasting.yaml  # Forecasting task configuration
│   └── classification.yaml  # Classification task configuration
│
├── outputs/
│   ├── logs/             # Experiment logs
│   ├── plots/            # Generated visualization plots
│   ├── tables/           # Results tables (CSV, JSON)
│   └── checkpoints/      # Model checkpoints
│
├── src/
│   ├── preprocessing/        # Data loading and preprocessing
│   │   ├── loader.py         # Data loading interface
│   │   ├── windowing.py      # Time series windowing
│   │   ├── normalize.py      # Data normalization (minmax, zscore)
│   │   └── synthetic_data.py # Synthetic data generation
│   │
│   ├── baselines/            # Classical baselines
│   │   └── lstm.py           # LSTM model and trainer
│   │
│   ├── methods/              # LLM-based methods
│   │   ├── direct_query.py       # Direct LLM querying
│   │   ├── prompt_design.py      # Improved prompting techniques
│   │   ├── tokenization.py       # Discrete tokenization approach
│   │   ├── finetune_llm.py       # Fine-tuning placeholder
│   │   └── model_integration.py  # Hybrid model placeholder
│   │
│   ├── evaluation/           # Metrics and visualization
│   │   ├── metrics.py        # Forecasting and classification metrics
│   │   ├── plots.py          # Plotting utilities
│   │   └── compare_methods.py # Benchmark orchestration
│   │
│   ├── utils/                # Utilities
│   │   ├── config.py         # Configuration management
│   │   ├── logger.py         # Logging setup
│   │   └── helpers.py        # Helper functions
│   │
│   └── main.py              # CLI entry point
│
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── .gitignore               # Git ignore rules
```

## Installation

### 1. Clone or download the project

```bash
cd llm_timeseries_benchmark
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

This will install:
- numpy, pandas, matplotlib, seaborn (data & visualization)
- scikit-learn (metrics)
- pyyaml (configuration)
- torch (deep learning)

## Quick Start

### Generate Synthetic Data

```bash
python src/main.py --generate-data
```

This creates demo datasets in `data/processed/`:
- `forecasting_data.npy` - 1000-step time series
- `classification_data.npy` - 500 sequences with 3 classes

### Run a Single Method

#### Run LSTM on Forecasting
```bash
python src/main.py --task forecasting --method lstm --epochs 50
```

#### Run Direct Query on Classification
```bash
python src/main.py --task classification --method direct_query
```

#### Run Tokenization on Forecasting with custom parameters
```bash
python src/main.py --task forecasting --method tokenization --input-length 15
```

### Run All Methods (Benchmark)

```bash
python src/main.py --task forecasting --method all
```

or

```bash
python src/main.py --task classification --method all
```

This runs all implemented methods and generates:
- Comparison table (CSV)
- Visualization plots
- Detailed metrics

## Method Descriptions

### 1. LSTM Baseline
- **Type**: Classical deep learning
- **Architecture**: 1-2 layer LSTM with dense output
- **Best for**: Establishing performance baseline
- **Training**: Required (50 epochs default)
- **Status**: ✅ Fully implemented

**Example**:
```bash
python src/main.py --task forecasting --method lstm --epochs 100
```

### 2. Direct Query
- **Type**: LLM-based heuristic reasoning
- **Approach**: Convert sequence to text → query LLM → parse response
- **For Forecasting**: Extrapolate based on recent trend
- **For Classification**: Pattern similarity-based inference
- **Training**: None (inference only)
- **Status**: ✅ Fully implemented (simulated LLM)

**Example**:
```bash
python src/main.py --task classification --method direct_query
```

**Note**: Currently uses heuristic simulation. To integrate real LLM (OpenAI, Anthropic), modify `query_model()` to call their APIs.

### 3. Prompt Design
- **Type**: LLM-based with sophisticated prompting
- **Improvements over Direct Query**:
  - In-context learning with examples
  - Statistical feature hints
  - Structured output format
- **Training**: None (inference only)
- **Status**: ✅ Fully implemented (simulated LLM)

**Example**:
```bash
python src/main.py --task forecasting --method prompt_design
```

### 4. Tokenization
- **Type**: Discrete representation learning
- **Approach**:
  - Bin continuous values into N discrete tokens
  - Learn token transition patterns
  - Use pattern similarity for classification
- **For Forecasting**: N-gram transitions predict next token
- **For Classification**: Token frequency patterns vs class prototypes
- **Training**: Required (learns transitions/patterns)
- **Status**: ✅ Fully implemented

**Example**:
```bash
python src/main.py --task classification --method tokenization --input-length 50
```

### 5. Fine-tuning (Placeholder)
- **Type**: LLM fine-tuning placeholder
- **Status**: 🔲 Structured skeleton (TODO: implement)
- **Designed for**: Future extension with real LLM APIs

To implement, would need:
1. Connect to OpenAI API, Anthropic API, or open-source LLMs
2. Format data as instruction-response pairs
3. Submit fine-tuning jobs
4. Monitor and save checkpoints

### 6. Model Integration (Placeholder)
- **Type**: Hybrid encoder + LLM integration
- **Status**: 🔲 Structured skeleton (TODO: implement)
- **Architecture idea**:
  ```
  Input → [LSTM Encoder] → Features
       → [LLM Embeddings]  → Features
            ↓
         [Fusion Layer]
            ↓
          Output
  ```

## Command-Line Usage

```bash
python src/main.py [OPTIONS]

Options:
  --task {forecasting, classification}
                        Task type (default: forecasting)
  --method {lstm, direct_query, prompt_design, tokenization, 
            finetune_llm, model_integration, all}
                        Method to run (default: lstm)
  --epochs EPOCHS       LSTM training epochs (default: 50)
  --input-length N      Input window length (default: 10)
  --batch-size N        Batch size for LSTM (default: 32)
  --generate-data       Generate synthetic data before running
  --save-plots          Save result visualizations
  --verbose             Print detailed output
  --config FILE         Load configuration from YAML file
```

## Examples

### Example 1: Complete Forecasting Benchmark
```bash
# Generate data, run all methods, save plots
python src/main.py --task forecasting --method all --generate-data --save-plots --verbose
```

### Example 2: Single Method with Custom Parameters
```bash
# Run LSTM on classification with 100 epochs and window size 20
python src/main.py --task classification --method lstm --epochs 100 --input-length 20
```

### Example 3: Inference Only (No Training)
```bash
# Run Direct Query (no training required)
python src/main.py --task forecasting --method direct_query --save-plots
```

### Example 4: Using Configuration File
```bash
# Load settings from config file
python src/main.py --config configs/forecasting.yaml
```

## Output

### Metrics (Forecasting)
- **MAE** (Mean Absolute Error): Average absolute difference
- **RMSE** (Root Mean Squared Error): Penalizes larger errors more
- **MSE** (Mean Squared Error): Squared errors
- **MAPE** (Mean Absolute Percentage Error): Percentage-based metric

### Metrics (Classification)
- **Accuracy**: Percentage of correct predictions
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1 Score**: Harmonic mean of Precision and Recall
- **Confusion Matrix**: Detailed breakdown of predictions per class

### Generated Files

When running `--method all`:
```
outputs/
├── logs/
│   └── llm_timeseries_benchmark.log
├── tables/
│   ├── forecasting_results.csv
│   └── forecasting_results.json
└── plots/
    ├── forecasting_lstm.png
    ├── forecasting_direct_query.png
    ├── forecasting_prompt_design.png
    ├── forecasting_tokenization.png
    └── forecasting_comparison.png
```

## Data Format

### Synthetic Forecasting Data
- **Shape**: (1000,) - 1D time series
- **Pattern**: Sine wave + trend + noise
- **Generated by**: `synthetic_data.generate_forecasting_data()`

After windowing: (990, 10) inputs → (990,) targets

### Synthetic Classification Data
- **Shape**: (500, 50) - 500 sequences of length 50
- **Classes**: 3 (Sine, Square wave, Sawtooth)
- **Generated by**: `synthetic_data.generate_classification_data()`

## Using Custom Data

To load your own data:

```python
from src.preprocessing.loader import DataLoader

# Load custom forecasting data
loader = DataLoader(task='forecasting', data_dir='my_data/')
X_train, X_test, y_train, y_test = loader.load(input_length=10)

# Now use with any method
from src.baselines.lstm import LSTMModel, LSTMTrainer
# ... your code
```

## Extending the Framework

### Adding a New Method

1. Create a new file in `src/methods/my_method.py`
2. Implement classes with these interfaces:

```python
class MyMethodForecasting:
    def fit(self, X_train, y_train):
        pass
    
    def predict(self, X):
        pass
    
    def predict_batch(self, X):
        pass
```

3. Register in `src/main.py` under `run_single_method()`

### Integrating Real LLM APIs

**For Direct Query / Prompt Design**:

In `src/methods/direct_query.py`, replace the heuristic in `query_model()`:

```python
# Old heuristic:
# next_value = compute_heuristic(sequence)

# New - call real API:
import openai
response = openai.ChatCompletion.create(
    model="gpt-3.5-turbo",
    messages=[{"role": "user", "content": prompt}]
)
response_text = response['choices'][0]['message']['content']
```

### Implementing Fine-tuning

In `src/methods/finetune_llm.py`:

```python
def fit(self, X_train, y_train, ...):
    # 1. Format data as training pairs
    training_data = format_for_api(X_train, y_train)
    
    # 2. Upload to API
    file_response = openai.File.create(file=training_data)
    
    # 3. Start fine-tuning job
    job = openai.FineTune.create(
        training_file=file_response['id'],
        model="gpt-3.5-turbo"
    )
    
    # 4. Poll for completion
    # ...
```

## Project Philosophy

This framework prioritizes:
- **Modularity**: Each method is independent and can be extended
- **Clarity**: Code is readable with comprehensive docstrings
- **Accessibility**: Works for beginners with synthetic data
- **Extensibility**: Clean interfaces for adding new methods
- **Reproducibility**: Configuration files and logging for experiments

## Troubleshooting

### Issue: ImportError when running main.py
**Solution**: Make sure you're running from the project root:
```bash
# From project root
python src/main.py --task forecasting --method lstm
```

### Issue: No data found error
**Solution**: Generate synthetic data first:
```bash
python src/main.py --generate-data
```

### Issue: CUDA out of memory
**Solution**: Reduce batch size or use CPU:
```bash
# The framework defaults to CPU. For GPU, modify main.py:
trainer = LSTMTrainer(model, device='cuda')
```

### Issue: Slow LSTM training
**Solution**: Reduce epochs or increase learning rate:
```bash
python src/main.py --method lstm --epochs 20 
# Or modify in configs/forecasting.yaml
```

## Future Enhancements

- [ ] Implement actual fine-tuning with OpenAI/Anthropic APIs
- [ ] Implement hybrid encoder + LLM architecture
- [ ] Add more LLM-based methods (chain-of-thought, retrieval-augmented generation)
- [ ] Support for real-world datasets (UCR, Yahoo Finance, etc.)
- [ ] Distributed training for large datasets
- [ ] Web interface for interactive experimentation
- [ ] Integration with Weights & Biases for experiment tracking

## References

- Inspired by: "Empowering Time Series Analysis with Large Language Models: A Survey"
- PyTorch: https://pytorch.org/
- Scikit-learn: https://scikit-learn.org/
- OpenAI API: https://platform.openai.com/docs/api-reference

## License

This project is provided as-is for research and educational purposes.

## Contributing

We welcome contributions! Feel free to:
1. Add new methods
2. Improve existing implementations
3. Fix bugs
4. Enhance documentation
5. Add support for new datasets

## Questions & Support

For questions or issues:
1. Check this README first
2. Review the source code (all functions have docstrings)
3. Run with `--verbose` flag for detailed output
4. Check `outputs/logs/` for debug information

---

**Happy Benchmarking! 🚀**
