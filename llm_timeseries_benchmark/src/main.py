"""
Main entry point for the LLM timeseries benchmark project.

This module provides the command-line interface for running experiments,
selecting tasks and methods, training models, and generating results.

Usage examples:
    python src/main.py --task forecasting --method lstm
    python src/main.py --task classification --method prompt_design
    python src/main.py --task forecasting --method all
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
from typing import Dict

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from preprocessing.loader import DataLoader
from preprocessing.synthetic_data import generate_and_save_demo_data
from baselines.lstm import LSTMModel, LSTMTrainer
from methods.direct_query import DirectQueryForecasting, DirectQueryClassification
from methods.prompt_design import PromptDesignForecasting, PromptDesignClassification
from methods.tokenization import TokenizationForecasting, TokenizationClassification
from methods.finetune_llm import create_finetuner
from methods.model_integration import create_hybrid_model
from evaluation.metrics import compute_metrics
from evaluation.plots import plot_results, TimeSeriesPlotter
from evaluation.compare_methods import run_benchmark
from utils.config import load_config
from utils.logger import get_logger
from utils.helpers import get_output_dir, get_data_dir


def _to_serializable(value):
    """Convert numpy scalars/arrays into JSON-safe Python values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _to_serializable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_serializable(v) for v in value]
    return value


def run_single_method(task: str,
                     method: str,
                     input_length: int = 10,
                     lstm_epochs: int = 50,
                     verbose: bool = False) -> Dict:
    """
    Run a single method on a task.
    
    Args:
        task: Task type ('forecasting' or 'classification').
        method: Method name ('lstm', 'direct_query', 'prompt_design', 'tokenization').
        input_length: Window length for preprocessing.
        lstm_epochs: LSTM training epochs.
        verbose: Print detailed output.
    
    Returns:
        Dict: Results including metrics and predictions.
    """
    logger = get_logger()
    
    logger.info(f"Running {method} on {task} task")
    
    # Load data
    loader = DataLoader(task=task)
    X_train, X_test, y_train, y_test = loader.load(input_length=input_length)
    
    logger.info(f"Data loaded: X_train {X_train.shape}, X_test {X_test.shape}")
    
    # Run selected method
    if method == 'lstm':
        return _run_lstm(X_train, y_train, X_test, y_test, task, lstm_epochs, verbose)
    elif method == 'direct_query':
        return _run_direct_query(X_train, y_train, X_test, y_test, task)
    elif method == 'prompt_design':
        return _run_prompt_design(X_train, y_train, X_test, y_test, task)
    elif method == 'tokenization':
        return _run_tokenization(X_train, y_train, X_test, y_test, task)
    elif method == 'finetune_llm':
        return _run_finetune(X_train, y_train, X_test, y_test, task)
    elif method == 'model_integration':
        return _run_model_integration(X_train, y_train, X_test, y_test, task)
    else:
        raise ValueError(f"Unknown method: {method}")


def _run_lstm(X_train, y_train, X_test, y_test, task, epochs, verbose):
    """Run LSTM baseline."""
    logger = get_logger()
    
    # Reshape for LSTM
    if len(X_train.shape) == 2:
        X_train = X_train[:, :, np.newaxis]
        X_test = X_test[:, :, np.newaxis]
    
    input_size = X_train.shape[-1]
    output_size = 1 if task == 'forecasting' else len(np.unique(y_train))
    
    model = LSTMModel(input_size=input_size, hidden_size=64, output_size=output_size, task=task)
    trainer = LSTMTrainer(model, task=task)
    
    logger.info(f"Training LSTM for {epochs} epochs...")
    history = trainer.train(X_train, y_train, X_val=X_test, y_val=y_test,
                           epochs=epochs, verbose=verbose)
    
    y_pred = trainer.predict(X_test)
    if task == 'classification':
        y_pred = np.argmax(y_pred, axis=1)
    else:
        y_pred = y_pred.flatten()
    
    metrics = compute_metrics(y_test, y_pred, task=task)
    
    # Save checkpoint
    checkpoint_dir = get_output_dir('checkpoints')
    checkpoint_path = checkpoint_dir / 'lstm_model.pth'
    trainer.save_model(str(checkpoint_path))
    logger.info(f"Saved checkpoint to {checkpoint_path}")
    
    return {
        'method': 'lstm',
        'task': task,
        'metrics': metrics,
        'y_pred': y_pred,
        'y_test': y_test,
        'history': history
    }


def _save_single_run_outputs(result: Dict, task: str, method: str) -> Dict[str, str]:
    """
    Save plots and result tables for a single run.

    Returns:
        Dict[str, str]: Saved output paths.
    """
    plots_dir = get_output_dir('plots')
    tables_dir = get_output_dir('tables')

    plot_path = plots_dir / f"{task}_{method}.png"
    plot_results(
        result['y_test'],
        result['y_pred'],
        task,
        method_name=method,
        save_path=str(plot_path),
    )

    table_json_path = tables_dir / f"{task}_{method}_metrics.json"
    with open(table_json_path, 'w', encoding='utf-8') as f:
        json.dump(
            _to_serializable({
                'method': result['method'],
                'task': result['task'],
                'metrics': result['metrics'],
            }),
            f,
            indent=2,
        )

    table_csv_path = tables_dir / f"{task}_{method}_metrics.csv"
    with open(table_csv_path, 'w', encoding='utf-8') as f:
        f.write("metric,value\n")
        for metric, value in result['metrics'].items():
            f.write(f"{metric},{_to_serializable(value)}\n")

    if result.get('history'):
        history_path = plots_dir / f"{task}_{method}_history.png"
        TimeSeriesPlotter.plot_training_history(result['history'], save_path=str(history_path))
    else:
        history_path = None

    return {
        'plot_path': str(plot_path),
        'table_json_path': str(table_json_path),
        'table_csv_path': str(table_csv_path),
        'history_path': str(history_path) if history_path else "",
    }


def _run_direct_query(X_train, y_train, X_test, y_test, task):
    """Run Direct Query method with training data for fit()."""
    logger = get_logger()
    logger.info("Running Direct Query method...")
    
    if task == 'forecasting':
        method = DirectQueryForecasting()
        y_pred = method.predict_batch(X_test)
    else:
        n_classes = len(np.unique(y_test))
        method = DirectQueryClassification(n_classes=n_classes)
        # Fit on training data to learn class prototypes
        method.fit(X_train, y_train)
        y_pred = method.predict_batch(X_test)
    
    metrics = compute_metrics(y_test, y_pred, task=task)
    
    return {
        'method': 'direct_query',
        'task': task,
        'metrics': metrics,
        'y_pred': y_pred,
        'y_test': y_test
    }


def _run_prompt_design(X_train, y_train, X_test, y_test, task):
    """Run Prompt Design method with training data for fit()."""
    logger = get_logger()
    logger.info("Running Prompt Design method...")
    
    if task == 'forecasting':
        method = PromptDesignForecasting()
        y_pred = method.predict_batch(X_test)
    else:
        n_classes = len(np.unique(y_test))
        method = PromptDesignClassification(n_classes=n_classes)
        # Fit on training data to learn class prototypes
        method.fit(X_train, y_train)
        y_pred = method.predict_batch(X_test)
    
    metrics = compute_metrics(y_test, y_pred, task=task)
    
    return {
        'method': 'prompt_design',
        'task': task,
        'metrics': metrics,
        'y_pred': y_pred,
        'y_test': y_test
    }


def _run_tokenization(X_train, y_train, X_test, y_test, task):
    """Run Tokenization method."""
    logger = get_logger()
    logger.info("Running Tokenization method...")
    
    if task == 'forecasting':
        method = TokenizationForecasting(n_tokens=20)
        method.fit(X_train)
        y_pred = method.predict_batch(X_test)
    else:
        n_classes = len(np.unique(y_train))
        method = TokenizationClassification(n_tokens=20, n_classes=n_classes)
        method.fit(X_train, y_train)
        y_pred = method.predict_batch(X_test)
    
    metrics = compute_metrics(y_test, y_pred, task=task)
    
    return {
        'method': 'tokenization',
        'task': task,
        'metrics': metrics,
        'y_pred': y_pred,
        'y_test': y_test
    }


def _run_finetune(X_train, y_train, X_test, y_test, task):
    """Run Fine-tuning placeholder method."""
    logger = get_logger()
    logger.info("Running Fine-tuning method (placeholder)...")
    
    finetuner = create_finetuner(task=task)
    finetuner.fit(X_train, y_train, epochs=3)
    y_pred = finetuner.predict(X_test)
    
    if task == 'classification' and len(y_pred.shape) > 1:
        y_pred = np.argmax(y_pred, axis=1)
    
    metrics = compute_metrics(y_test, y_pred, task=task)
    
    return {
        'method': 'finetune_llm',
        'task': task,
        'metrics': metrics,
        'y_pred': y_pred,
        'y_test': y_test,
        'note': 'Placeholder implementation - actual fine-tuning not available'
    }


def _run_model_integration(X_train, y_train, X_test, y_test, task):
    """Run Model Integration placeholder method."""
    logger = get_logger()
    logger.info("Running Model Integration method (placeholder)...")
    
    model = create_hybrid_model(task=task)
    model.fit(X_train, y_train, epochs=10)
    y_pred = model.predict(X_test)
    
    if task == 'classification' and len(y_pred.shape) > 1:
        y_pred = np.argmax(y_pred, axis=1)
    
    metrics = compute_metrics(y_test, y_pred, task=task)
    
    return {
        'method': 'model_integration',
        'task': task,
        'metrics': metrics,
        'y_pred': y_pred,
        'y_test': y_test,
        'note': 'Placeholder implementation - actual hybrid model not available'
    }


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='LLM Time Series Benchmark Framework',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/main.py --task forecasting --method lstm
  python src/main.py --task classification --method all
  python src/main.py --task forecasting --method prompt_design --epochs 100
  python src/main.py --task classification --method tokenization --input-length 15
        """
    )
    
    parser.add_argument('--task', type=str, default='forecasting',
                       choices=['forecasting', 'classification'],
                       help='Task type (default: forecasting)')
    
    parser.add_argument('--method', type=str, default='lstm',
                       choices=['lstm', 'direct_query', 'prompt_design', 'tokenization',
                               'finetune_llm', 'model_integration', 'all'],
                       help='Method to run (default: lstm)')
    
    parser.add_argument('--epochs', type=int, default=50,
                       help='LSTM training epochs (default: 50)')
    
    parser.add_argument('--input-length', type=int, default=10,
                       help='Input window length (default: 10)')
    
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for training (default: 32)')
    
    parser.add_argument('--generate-data', action='store_true',
                       help='Generate synthetic data before running')
    
    parser.add_argument('--save-plots', action='store_true',
                       help='Save result plots')
    
    parser.add_argument('--verbose', action='store_true',
                       help='Print detailed output')
    
    parser.add_argument('--config', type=str,
                       help='Config file to load')
    
    args = parser.parse_args()

    if args.config:
        config = load_config(args.config.replace('.yaml', ''))
        args.task = config.get('task', args.task)
        args.method = config.get('method', args.method)
        args.epochs = config.get('epochs', args.epochs)
        args.input_length = config.get('input_length', args.input_length)
        args.batch_size = config.get('batch_size', args.batch_size)
    
    # Initialize logger
    logger = get_logger()
    logger.info("="*60)
    logger.info("LLM Time Series Benchmark Framework")
    logger.info("="*60)
    logger.info(f"Task: {args.task}")
    logger.info(f"Method: {args.method}")
    
    # Generate data if requested
    if args.generate_data:
        logger.info("Generating synthetic data...")
        data_dir = get_data_dir('processed')
        generate_and_save_demo_data(str(data_dir))
    
    # Run benchmark
    try:
        if args.method == 'all':
            # Run all methods
            logger.info("Running all methods...")
            table_output_dir = get_output_dir('tables')
            results = run_benchmark(
                task=args.task,
                output_dir=str(table_output_dir),
                input_length=args.input_length,
                lstm_epochs=args.epochs
            )
            logger.info(f"Saved plots to {get_output_dir('plots')}")
            logger.info(f"Saved tables to {table_output_dir}")
        else:
            # Run single method
            result = run_single_method(
                task=args.task,
                method=args.method,
                input_length=args.input_length,
                lstm_epochs=args.epochs,
                verbose=args.verbose
            )
            
            # Print results
            logger.info("\n" + "="*60)
            logger.info("RESULTS")
            logger.info("="*60)
            logger.info(f"Method: {result['method']}")
            logger.info(f"Task: {result['task']}")
            logger.info("Metrics:")
            for metric, value in result['metrics'].items():
                logger.info(f"  {metric}: {value:.4f}")
            logger.info("="*60)

            output_paths = _save_single_run_outputs(result, args.task, args.method)
            logger.info(f"Saved plot to {output_paths['plot_path']}")
            logger.info(f"Saved tables to {get_output_dir('tables')}")
            if output_paths['history_path']:
                logger.info(f"Saved training history plot to {output_paths['history_path']}")
        
        logger.info("\nBenchmark completed successfully!")
        return 0
    
    except Exception as e:
        logger.error(f"Error during benchmark: {str(e)}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
