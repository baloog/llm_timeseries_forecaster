"""Create presentation-quality visualizations for the synthetic dataset."""

from __future__ import annotations

import logging
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "synthetic_data_visualization"
PLOTS_DIR = OUTPUT_DIR / "plots"
TABLES_DIR = OUTPUT_DIR / "tables"
LOGS_DIR = OUTPUT_DIR / "logs"
LOG_PATH = LOGS_DIR / "visualization.log"

FORECASTING_DATA_PATH = DATA_DIR / "forecasting_data.npy"
FORECASTING_TARGETS_PATH = DATA_DIR / "forecasting_targets.npy"
CLASSIFICATION_DATA_PATH = DATA_DIR / "classification_data.npy"
CLASSIFICATION_LABELS_PATH = DATA_DIR / "classification_labels.npy"

RANDOM_SEED = 42
SEQUENCE_LENGTH = 50

COLORS = {
    "class_0": "#4C78A8",
    "class_1": "#F58518",
    "class_2": "#54A24B",
    "forecasting": "#E45756",
    "neutral": "#72B7B2",
}


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set deterministic seeds for reproducible random sampling."""
    random.seed(seed)
    np.random.seed(seed)


def setup_output_dirs() -> None:
    """Create the isolated output folder structure."""
    for directory in [PLOTS_DIR, TABLES_DIR, LOGS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def setup_logger() -> logging.Logger:
    """Configure a file and console logger for the visualization run."""
    logger = logging.getLogger("synthetic_data_visualization")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    file_handler = logging.FileHandler(LOG_PATH)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def safe_load_array(path: Path) -> np.ndarray | None:
    """Load a numpy array if it exists, otherwise return None."""
    if not path.exists():
        return None
    return np.load(path)


def ensure_2d_sequences(data: np.ndarray, dataset_name: str) -> np.ndarray:
    """Convert supported sequence shapes to (samples, sequence_length)."""
    if data.ndim == 1:
        return data.reshape(1, -1)
    if data.ndim == 2:
        return data
    if data.ndim == 3 and data.shape[-1] == 1:
        return data[:, :, 0]
    raise ValueError(f"Unsupported shape for {dataset_name}: {data.shape}")


def derive_forecasting_windows(series: np.ndarray, window_size: int = SEQUENCE_LENGTH) -> Tuple[np.ndarray, np.ndarray]:
    """Create visualization-friendly forecasting windows from a raw 1D series."""
    if series.ndim != 1:
        raise ValueError(f"Expected 1D forecasting series when deriving windows, got shape {series.shape}")
    if len(series) <= window_size:
        raise ValueError(
            f"Forecasting series length {len(series)} is too short to derive {window_size}-step windows."
        )

    inputs = []
    targets = []
    for start_index in range(len(series) - window_size):
        end_index = start_index + window_size
        inputs.append(series[start_index:end_index])
        targets.append(series[end_index])

    return np.asarray(inputs, dtype=np.float32), np.asarray(targets, dtype=np.float32)


def load_synthetic_data(logger: logging.Logger) -> Dict[str, np.ndarray]:
    """Load synthetic classification data and forecasting data safely."""
    classification_data = safe_load_array(CLASSIFICATION_DATA_PATH)
    classification_labels = safe_load_array(CLASSIFICATION_LABELS_PATH)
    forecasting_data = safe_load_array(FORECASTING_DATA_PATH)
    forecasting_targets = safe_load_array(FORECASTING_TARGETS_PATH)

    missing = []
    if classification_data is None:
        missing.append(CLASSIFICATION_DATA_PATH)
    if classification_labels is None:
        missing.append(CLASSIFICATION_LABELS_PATH)
    if forecasting_data is None:
        missing.append(FORECASTING_DATA_PATH)

    if missing:
        missing_list = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(f"Required synthetic files are missing:\n{missing_list}")

    classification_sequences = ensure_2d_sequences(classification_data, "classification_data")
    classification_labels = np.asarray(classification_labels).reshape(-1)

    logger.info("Loaded classification_data shape: %s", classification_data.shape)
    logger.info("Loaded classification_labels shape: %s", classification_labels.shape)
    logger.info("Loaded forecasting_data shape: %s", forecasting_data.shape)

    if forecasting_targets is not None:
        logger.info("Loaded forecasting_targets shape: %s", forecasting_targets.shape)

    # Support both direct window arrays and the current raw 1D forecasting series.
    if forecasting_data.ndim == 1:
        forecasting_series = forecasting_data.astype(np.float32)
        forecasting_windows, derived_targets = derive_forecasting_windows(forecasting_series, window_size=SEQUENCE_LENGTH)
        if forecasting_targets is None:
            logger.info(
                "forecasting_targets.npy was not found. Derived %d forecasting targets from the raw 1D series.",
                len(derived_targets),
            )
            forecasting_targets = derived_targets
        else:
            forecasting_targets = np.asarray(forecasting_targets).reshape(-1)
            if len(forecasting_targets) != len(forecasting_windows):
                logger.info(
                    "forecasting_targets.npy length did not match derived windows. Using derived targets instead."
                )
                forecasting_targets = derived_targets
    else:
        forecasting_windows = ensure_2d_sequences(forecasting_data, "forecasting_data").astype(np.float32)
        if forecasting_targets is None:
            raise FileNotFoundError(
                f"{FORECASTING_TARGETS_PATH} is required when forecasting_data is already windowed."
            )
        forecasting_targets = np.asarray(forecasting_targets).reshape(-1)
        forecasting_series = forecasting_windows.reshape(-1)

    if len(classification_sequences) != len(classification_labels):
        raise ValueError(
            "classification_data and classification_labels do not have the same number of samples: "
            f"{len(classification_sequences)} vs {len(classification_labels)}"
        )
    if len(forecasting_windows) != len(forecasting_targets):
        raise ValueError(
            "forecasting windows and targets do not have the same number of samples: "
            f"{len(forecasting_windows)} vs {len(forecasting_targets)}"
        )

    logger.info("Visualization classification sequences shape: %s", classification_sequences.shape)
    logger.info("Visualization forecasting windows shape: %s", forecasting_windows.shape)
    logger.info("Visualization forecasting targets shape: %s", forecasting_targets.shape)

    return {
        "classification_sequences": classification_sequences.astype(np.float32),
        "classification_labels": classification_labels.astype(np.int64),
        "forecasting_windows": forecasting_windows.astype(np.float32),
        "forecasting_targets": forecasting_targets.astype(np.float32),
        "forecasting_series": forecasting_series.astype(np.float32),
    }


def save_summary_table(data: Dict[str, np.ndarray], logger: logging.Logger) -> None:
    """Save high-level dataset statistics for quick inspection."""
    rows = []

    summary_datasets = {
        "classification_sequences": data["classification_sequences"],
        "forecasting_windows": data["forecasting_windows"],
        "forecasting_targets": data["forecasting_targets"].reshape(-1, 1),
    }

    for dataset_name, values in summary_datasets.items():
        rows.append(
            {
                "dataset_name": dataset_name,
                "number_of_samples": int(values.shape[0]),
                "sequence_length": int(values.shape[1]),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }
        )

    summary_df = pd.DataFrame(rows)
    output_path = TABLES_DIR / "data_summary.csv"
    summary_df.to_csv(output_path, index=False)
    logger.info("Saved summary table: %s", output_path)


def save_plot(fig: plt.Figure, output_path: Path, logger: logging.Logger) -> None:
    """Save a plot with consistent export settings."""
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved plot: %s", output_path)


def plot_random_classification_sequences(sequences: np.ndarray, logger: logging.Logger) -> None:
    """Plot 10 random classification sequences to show overall variability."""
    rng = np.random.default_rng(RANDOM_SEED)
    sample_indices = rng.choice(len(sequences), size=min(10, len(sequences)), replace=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    for index in sample_indices:
        ax.plot(sequences[index], alpha=0.8, linewidth=1.5)

    ax.set_title("Classification Dataset: 10 Random Sequences")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Signal Value")
    ax.grid(True, alpha=0.25)

    save_plot(fig, PLOTS_DIR / "classification_random_sequences.png", logger)


def plot_sequences_for_each_class(sequences: np.ndarray, labels: np.ndarray, logger: logging.Logger) -> None:
    """Plot 10 sequences per class so class-specific waveforms are easy to compare."""
    rng = np.random.default_rng(RANDOM_SEED)

    for class_label in sorted(np.unique(labels)):
        class_sequences = sequences[labels == class_label]
        sample_indices = rng.choice(len(class_sequences), size=min(10, len(class_sequences)), replace=False)

        fig, ax = plt.subplots(figsize=(10, 6))
        for index in sample_indices:
            ax.plot(class_sequences[index], color=COLORS[f"class_{class_label}"], alpha=0.7, linewidth=1.5)

        ax.set_title(f"Class {class_label}: 10 Example Sequences")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Signal Value")
        ax.grid(True, alpha=0.25)

        save_plot(fig, PLOTS_DIR / f"class_{class_label}_sequences.png", logger)


def plot_class_mean_patterns(sequences: np.ndarray, labels: np.ndarray, logger: logging.Logger) -> None:
    """Plot mean waveform patterns for all classes on one axis."""
    fig, ax = plt.subplots(figsize=(10, 6))

    for class_label in sorted(np.unique(labels)):
        class_mean = sequences[labels == class_label].mean(axis=0)
        ax.plot(
            class_mean,
            label=f"Class {class_label}",
            color=COLORS[f"class_{class_label}"],
            linewidth=2.4,
        )

    ax.set_title("Class Mean Patterns")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Mean Signal Value")
    ax.legend()
    ax.grid(True, alpha=0.25)

    save_plot(fig, PLOTS_DIR / "class_mean_patterns.png", logger)


def plot_class_variability_patterns(sequences: np.ndarray, labels: np.ndarray, logger: logging.Logger) -> None:
    """Plot class means with a shaded standard deviation band."""
    fig, ax = plt.subplots(figsize=(10, 6))
    timesteps = np.arange(sequences.shape[1])

    for class_label in sorted(np.unique(labels)):
        class_sequences = sequences[labels == class_label]
        class_mean = class_sequences.mean(axis=0)
        class_std = class_sequences.std(axis=0)
        color = COLORS[f"class_{class_label}"]

        ax.plot(timesteps, class_mean, label=f"Class {class_label}", color=color, linewidth=2.2)
        ax.fill_between(
            timesteps,
            class_mean - class_std,
            class_mean + class_std,
            color=color,
            alpha=0.18,
        )

    ax.set_title("Class Variability Patterns")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Signal Value")
    ax.legend()
    ax.grid(True, alpha=0.25)

    save_plot(fig, PLOTS_DIR / "class_variability_patterns.png", logger)


def plot_forecasting_input_vs_target(windows: np.ndarray, targets: np.ndarray, logger: logging.Logger) -> None:
    """Show how each forecasting window relates to its next-step target."""
    rng = np.random.default_rng(RANDOM_SEED)
    sample_indices = np.sort(rng.choice(len(windows), size=min(20, len(windows)), replace=False))

    fig, axes = plt.subplots(4, 5, figsize=(16, 10), sharex=True, sharey=True)
    axes = axes.flatten()
    timesteps = np.arange(windows.shape[1])

    for axis, sample_index in zip(axes, sample_indices):
        sequence = windows[sample_index]
        target = targets[sample_index]
        axis.plot(timesteps, sequence, color=COLORS["neutral"], linewidth=1.5)
        axis.scatter([timesteps[-1] + 1], [target], color=COLORS["forecasting"], s=32, label="Target")
        axis.set_title(f"Sample {sample_index}", fontsize=9)
        axis.grid(True, alpha=0.2)

    for axis in axes[len(sample_indices) :]:
        axis.axis("off")

    axes[0].set_ylabel("Signal")
    axes[5].set_ylabel("Signal")
    axes[10].set_ylabel("Signal")
    axes[15].set_ylabel("Signal")
    for axis in axes[-5:]:
        axis.set_xlabel("Timestep")

    handles = [
        plt.Line2D([0], [0], color=COLORS["neutral"], linewidth=1.5, label="Input Sequence"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["forecasting"], markersize=7, label="Target"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False)
    fig.suptitle("Forecasting Input Windows and Next-Step Targets", fontsize=14, y=1.02)

    save_plot(fig, PLOTS_DIR / "forecasting_input_vs_target.png", logger)


def plot_forecasting_target_distribution(targets: np.ndarray, logger: logging.Logger) -> None:
    """Plot the distribution of forecasting target values."""
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(targets, bins=30, kde=True, ax=ax, color=COLORS["forecasting"])
    ax.set_title("Forecasting Target Distribution")
    ax.set_xlabel("Target Value")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.2, axis="y")

    save_plot(fig, PLOTS_DIR / "forecasting_target_distribution.png", logger)


def plot_sequence_heatmap(sequences: np.ndarray, logger: logging.Logger) -> None:
    """Create a heatmap so global sample-to-sample waveform variation is visible."""
    display_sequences = sequences[: min(200, len(sequences))]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(display_sequences, cmap="viridis", ax=ax, cbar_kws={"label": "Signal Value"})
    ax.set_title("Classification Sequence Heatmap (First 200 Samples)")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Sample Index")

    save_plot(fig, PLOTS_DIR / "sequence_heatmap.png", logger)


def plot_class_distribution(labels: np.ndarray, logger: logging.Logger) -> None:
    """Plot the class balance across the classification dataset."""
    unique_labels, counts = np.unique(labels, return_counts=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    bar_colors = [COLORS[f"class_{int(label)}"] for label in unique_labels]
    bars = ax.bar(unique_labels.astype(str), counts, color=bar_colors)
    ax.set_title("Classification Class Distribution")
    ax.set_xlabel("Class Label")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.2, axis="y")

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), str(int(count)), ha="center", va="bottom")

    save_plot(fig, PLOTS_DIR / "class_distribution.png", logger)


def compute_sequence_slopes(sequences: np.ndarray) -> np.ndarray:
    """Compute a simple linear slope for each sequence."""
    x_values = np.arange(sequences.shape[1], dtype=np.float32)
    centered_x = x_values - x_values.mean()
    denominator = np.sum(centered_x ** 2)

    centered_sequences = sequences - sequences.mean(axis=1, keepdims=True)
    slopes = centered_sequences @ centered_x / denominator
    return slopes


def plot_trend_distribution(sequences: np.ndarray, logger: logging.Logger) -> None:
    """Plot the distribution of sequence slopes to summarize trend behavior."""
    slopes = compute_sequence_slopes(sequences)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(slopes, bins=30, kde=True, ax=ax, color=COLORS["neutral"])
    ax.set_title("Sequence Trend Distribution")
    ax.set_xlabel("Estimated Sequence Slope")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.2, axis="y")

    save_plot(fig, PLOTS_DIR / "sequence_trend_distribution.png", logger)


def main() -> None:
    """Run the isolated synthetic data visualization workflow."""
    setup_output_dirs()
    set_seed()
    logger = setup_logger()

    logger.info("Project root: %s", PROJECT_ROOT)
    logger.info("Data directory: %s", DATA_DIR)
    logger.info("Output directory: %s", OUTPUT_DIR)

    data = load_synthetic_data(logger)

    save_summary_table(data, logger)
    plot_random_classification_sequences(data["classification_sequences"], logger)
    plot_sequences_for_each_class(data["classification_sequences"], data["classification_labels"], logger)
    plot_class_mean_patterns(data["classification_sequences"], data["classification_labels"], logger)
    plot_class_variability_patterns(data["classification_sequences"], data["classification_labels"], logger)
    plot_forecasting_input_vs_target(data["forecasting_windows"], data["forecasting_targets"], logger)
    plot_forecasting_target_distribution(data["forecasting_targets"], logger)
    plot_sequence_heatmap(data["classification_sequences"], logger)
    plot_class_distribution(data["classification_labels"], logger)
    plot_trend_distribution(data["classification_sequences"], logger)

    logger.info("Synthetic data visualization completed successfully.")


if __name__ == "__main__":
    main()
