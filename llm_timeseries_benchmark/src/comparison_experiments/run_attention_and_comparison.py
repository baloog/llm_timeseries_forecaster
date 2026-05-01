"""Run isolated attention visualization and LSTM vs Transformer comparisons."""

from __future__ import annotations

import copy
import logging
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from comparison_experiments.attention_transformer_model import (  # noqa: E402
    AttentionTimeSeriesTransformerClassifier,
    AttentionTimeSeriesTransformerRegressor,
)


SEED = 42
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS = 30
EARLY_STOPPING_PATIENCE = 5
TRANSFORMER_CONFIG = {
    "d_model": 64,
    "nhead": 4,
    "num_layers": 2,
    "dim_feedforward": 128,
    "dropout": 0.1,
}
LSTM_CONFIG = {
    "hidden_size": 64,
    "num_layers": 2,
    "dropout": 0.1,
}

DATA_DIR = PROJECT_ROOT / "outputs" / "standardized_synthetic_pipeline" / "data"
EXPERIMENT_DIR = PROJECT_ROOT / "outputs" / "attention_lstm_transformer_comparison"
PREVIOUS_TRANSFORMER_DIR = PROJECT_ROOT / "outputs" / "transformer_synthetic"
LOG_PATH = EXPERIMENT_DIR / "logs" / "attention_lstm_transformer_comparison.log"


class ForecastingDataset(Dataset):
    """Simple dataset wrapper for regression targets."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32).reshape(-1, 1))

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[index], self.y[index]


class ClassificationDataset(Dataset):
    """Simple dataset wrapper for integer class labels."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[index], self.y[index]


class LSTMRegressor(nn.Module):
    """Standalone LSTM regressor used only for this isolated experiment."""

    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_output, _ = self.lstm(x)
        last_timestep = sequence_output[:, -1, :]
        return self.output_layer(last_timestep)


class LSTMClassifier(nn.Module):
    """Standalone LSTM classifier used only for this isolated experiment."""

    def __init__(
        self,
        input_size: int,
        num_classes: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.output_layer = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_output, _ = self.lstm(x)
        last_timestep = sequence_output[:, -1, :]
        return self.output_layer(last_timestep)


def set_random_seed(seed: int = SEED) -> None:
    """Make results reproducible across NumPy, Python, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def setup_logger(log_path: Path) -> logging.Logger:
    """Create a logger that writes both to console and the experiment log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("attention_lstm_transformer_comparison")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    return logger


def create_output_directories() -> None:
    """Create the isolated output folder structure."""
    for subdir in ["checkpoints", "tables", "plots", "predictions", "logs", "attention"]:
        (EXPERIMENT_DIR / subdir).mkdir(parents=True, exist_ok=True)


def required_data_files() -> List[str]:
    """Return the standardized data files required by this experiment."""
    return [
        "forecasting_X_train.npy",
        "forecasting_X_val.npy",
        "forecasting_X_test.npy",
        "forecasting_y_train.npy",
        "forecasting_y_val.npy",
        "forecasting_y_test.npy",
        "classification_X_train.npy",
        "classification_X_val.npy",
        "classification_X_test.npy",
        "classification_y_train.npy",
        "classification_y_val.npy",
        "classification_y_test.npy",
    ]


def standardized_data_exists() -> bool:
    """Check that every required standardized dataset file is available."""
    return all((DATA_DIR / filename).exists() for filename in required_data_files())


def load_standardized_data(logger: logging.Logger) -> Dict[str, np.ndarray]:
    """Load standardized synthetic forecasting and classification arrays."""
    data = {
        "forecast_X_train": np.load(DATA_DIR / "forecasting_X_train.npy"),
        "forecast_X_val": np.load(DATA_DIR / "forecasting_X_val.npy"),
        "forecast_X_test": np.load(DATA_DIR / "forecasting_X_test.npy"),
        "forecast_y_train": np.load(DATA_DIR / "forecasting_y_train.npy"),
        "forecast_y_val": np.load(DATA_DIR / "forecasting_y_val.npy"),
        "forecast_y_test": np.load(DATA_DIR / "forecasting_y_test.npy"),
        "class_X_train": np.load(DATA_DIR / "classification_X_train.npy"),
        "class_X_val": np.load(DATA_DIR / "classification_X_val.npy"),
        "class_X_test": np.load(DATA_DIR / "classification_X_test.npy"),
        "class_y_train": np.load(DATA_DIR / "classification_y_train.npy"),
        "class_y_val": np.load(DATA_DIR / "classification_y_val.npy"),
        "class_y_test": np.load(DATA_DIR / "classification_y_test.npy"),
    }

    logger.info("Dataset shapes:")
    for key, value in data.items():
        logger.info("%s: %s", key, value.shape)

    return data


def build_dataloaders(data: Dict[str, np.ndarray]) -> Dict[str, DataLoader]:
    """Create PyTorch data loaders for each split and task."""
    loaders = {
        "forecast_train": DataLoader(ForecastingDataset(data["forecast_X_train"], data["forecast_y_train"]), batch_size=BATCH_SIZE, shuffle=True),
        "forecast_val": DataLoader(ForecastingDataset(data["forecast_X_val"], data["forecast_y_val"]), batch_size=BATCH_SIZE, shuffle=False),
        "forecast_test": DataLoader(ForecastingDataset(data["forecast_X_test"], data["forecast_y_test"]), batch_size=BATCH_SIZE, shuffle=False),
        "class_train": DataLoader(ClassificationDataset(data["class_X_train"], data["class_y_train"]), batch_size=BATCH_SIZE, shuffle=True),
        "class_val": DataLoader(ClassificationDataset(data["class_X_val"], data["class_y_val"]), batch_size=BATCH_SIZE, shuffle=False),
        "class_test": DataLoader(ClassificationDataset(data["class_X_test"], data["class_y_test"]), batch_size=BATCH_SIZE, shuffle=False),
    }
    return loaders


def extract_predictions(model_output):
    """Handle both plain tensor models and models that also return attention."""
    if isinstance(model_output, tuple):
        return model_output[0]
    return model_output


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    optimizer: optim.Optimizer,
    loss_function: nn.Module,
    device: torch.device,
) -> float:
    """Train one epoch and return average loss."""
    model.train()
    total_loss = 0.0

    for batch_X, batch_y in data_loader:
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()
        outputs = extract_predictions(model(batch_X))
        loss = loss_function(outputs, batch_y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(data_loader), 1)


def evaluate_loss(
    model: nn.Module,
    data_loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
) -> float:
    """Compute validation loss without updating model weights."""
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch_X, batch_y in data_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            outputs = extract_predictions(model(batch_X))
            loss = loss_function(outputs, batch_y)
            total_loss += loss.item()

    return total_loss / max(len(data_loader), 1)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    logger: logging.Logger,
    checkpoint_path: Path,
    label: str,
) -> Tuple[nn.Module, Dict[str, List[float]], bool]:
    """Train a model with early stopping and save the best checkpoint."""
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_weights = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}
    early_stopped = False

    for epoch in range(EPOCHS):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_function, device)
        val_loss = evaluate_loss(model, val_loader, loss_function, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        logger.info("%s epoch %d/%d - train_loss=%.6f - val_loss=%.6f", label, epoch + 1, EPOCHS, train_loss, val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, checkpoint_path)
            logger.info("Saved improved checkpoint: %s", checkpoint_path)
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                early_stopped = True
                logger.info("%s early stopping triggered at epoch %d", label, epoch + 1)
                break

    model.load_state_dict(best_weights)
    if checkpoint_path.exists():
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    return model, history, early_stopped


def load_previous_transformer_history(task_name: str, logger: logging.Logger) -> Dict[str, List[float]]:
    """Reuse prior Transformer training history when a compatible checkpoint is loaded."""
    history_path = PREVIOUS_TRANSFORMER_DIR / "tables" / "transformer_training_history.csv"
    if not history_path.exists():
        logger.info("Previous Transformer history file not found: %s", history_path)
        return {"train_loss": [], "val_loss": []}

    history_df = pd.read_csv(history_path)
    task_rows = history_df.loc[history_df["task"] == task_name.lower()].sort_values("epoch")
    return {
        "train_loss": task_rows["train_loss"].tolist(),
        "val_loss": task_rows["val_loss"].tolist(),
    }


def try_load_compatible_transformer(
    model: nn.Module,
    previous_checkpoint: Path,
    experiment_checkpoint: Path,
    task_name: str,
    device: torch.device,
    logger: logging.Logger,
) -> Tuple[bool, Dict[str, List[float]]]:
    """Load a previous synthetic Transformer checkpoint only when it is fully compatible."""
    if not previous_checkpoint.exists():
        logger.info("No previous Transformer checkpoint found for %s at %s", task_name, previous_checkpoint)
        return False, {"train_loss": [], "val_loss": []}

    try:
        state_dict = torch.load(previous_checkpoint, map_location=device)
        model.load_state_dict(state_dict, strict=True)
        torch.save(model.state_dict(), experiment_checkpoint)
        logger.info("Loaded compatible Transformer checkpoint for %s from %s", task_name, previous_checkpoint)
        logger.info("Saved experiment copy of checkpoint to %s", experiment_checkpoint)
        return True, load_previous_transformer_history(task_name, logger)
    except Exception as error:
        logger.info("Previous Transformer checkpoint for %s is incompatible: %s", task_name, error)
        return False, {"train_loss": [], "val_loss": []}


def evaluate_forecasting_model(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Evaluate a forecasting model and return metrics plus prediction rows."""
    model.eval()
    actuals: List[np.ndarray] = []
    predictions: List[np.ndarray] = []

    with torch.no_grad():
        for batch_X, batch_y in data_loader:
            batch_X = batch_X.to(device)
            outputs = extract_predictions(model(batch_X)).cpu().numpy().reshape(-1)
            actuals.append(batch_y.numpy().reshape(-1))
            predictions.append(outputs)

    actual = np.concatenate(actuals)
    predicted = np.concatenate(predictions)

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    if np.all(np.abs(actual) > 1e-8):
        mape = np.mean(np.abs((actual - predicted) / np.abs(actual))) * 100.0
    else:
        mape = np.nan

    metrics = {"MAE": mae, "RMSE": rmse, "MAPE": mape}
    predictions_df = pd.DataFrame(
        {
            "sample_index": np.arange(len(actual)),
            "actual": actual,
            "predicted": predicted,
            "absolute_error": np.abs(actual - predicted),
            "signed_error": predicted - actual,
        }
    )
    return metrics, predictions_df


def evaluate_classification_model(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, float], pd.DataFrame, np.ndarray, np.ndarray]:
    """Evaluate a classification model and return metrics plus prediction rows."""
    model.eval()
    actuals: List[np.ndarray] = []
    predictions: List[np.ndarray] = []

    with torch.no_grad():
        for batch_X, batch_y in data_loader:
            batch_X = batch_X.to(device)
            logits = extract_predictions(model(batch_X))
            predicted_classes = torch.argmax(logits, dim=1).cpu().numpy()
            actuals.append(batch_y.numpy())
            predictions.append(predicted_classes)

    actual = np.concatenate(actuals)
    predicted = np.concatenate(predictions)

    metrics = {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, average="weighted", zero_division=0),
        "recall": recall_score(actual, predicted, average="weighted", zero_division=0),
        "f1_score": f1_score(actual, predicted, average="weighted", zero_division=0),
    }
    predictions_df = pd.DataFrame(
        {
            "sample_index": np.arange(len(actual)),
            "actual_class": actual.astype(int),
            "predicted_class": predicted.astype(int),
            "correct": (actual == predicted).astype(int),
        }
    )
    return metrics, predictions_df, actual, predicted


def collect_attention_weights(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Collect attention tensors with shape (layers, samples, heads, seq_len, seq_len)."""
    model.eval()
    batch_attention: List[np.ndarray] = []

    with torch.no_grad():
        for batch_X, _ in data_loader:
            batch_X = batch_X.to(device)
            _, attention_weights = model(batch_X)
            stacked = torch.stack([weights.detach().cpu() for weights in attention_weights], dim=0)
            batch_attention.append(stacked.numpy())

    return np.concatenate(batch_attention, axis=1)


def save_heatmap(matrix: np.ndarray, output_path: Path, title: str) -> None:
    """Save a simple heatmap using matplotlib only."""
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(matrix, aspect="auto", cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel("Key Timestep")
    ax.set_ylabel("Query Timestep")
    fig.colorbar(image, ax=ax, shrink=0.85)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_timestep_attention_plot(values: np.ndarray, output_path: Path, title: str) -> None:
    """Plot how much attention each timestep receives on average."""
    timesteps = np.arange(values.shape[0])
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(timesteps, values, color="tab:blue", marker="o", linewidth=1.5, markersize=3)
    ax.set_title(title)
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Average Attention Received")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def create_attention_artifacts(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    task_name: str,
    logger: logging.Logger,
) -> None:
    """Generate attention heatmaps and per-timestep importance CSVs."""
    attention = collect_attention_weights(model, test_loader, device)

    average_heatmap = attention.mean(axis=(0, 1, 2))
    sample_heatmap = attention[:, 0, :, :, :].mean(axis=(0, 1))
    timestep_importance = average_heatmap.mean(axis=0)

    attention_dir = EXPERIMENT_DIR / "attention"
    tables_dir = EXPERIMENT_DIR / "tables"

    save_heatmap(
        average_heatmap,
        attention_dir / f"{task_name}_average_attention_heatmap.png",
        f"{task_name.title()} Average Attention Heatmap",
    )
    save_heatmap(
        sample_heatmap,
        attention_dir / f"{task_name}_sample_attention_heatmap.png",
        f"{task_name.title()} Sample Attention Heatmap",
    )
    save_timestep_attention_plot(
        timestep_importance,
        attention_dir / f"{task_name}_timestep_attention_importance.png",
        f"{task_name.title()} Attention Importance Over Timesteps",
    )

    attention_df = pd.DataFrame(
        {
            "timestep": np.arange(timestep_importance.shape[0]),
            "average_attention_received": timestep_importance,
        }
    )
    attention_df.to_csv(tables_dir / f"{task_name}_attention_timestep_importance.csv", index=False)

    logger.info("Saved attention artifacts for %s", task_name)


def save_forecasting_predictions_plot(predictions_df: pd.DataFrame, output_path: Path, title: str) -> None:
    """Plot actual and predicted forecasting values for the first 100 test samples."""
    subset = predictions_df.head(100)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(subset["sample_index"], subset["actual"], label="Actual", linewidth=1.8)
    ax.plot(subset["sample_index"], subset["predicted"], label="Predicted", linewidth=1.5)
    ax.set_title(title)
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Value")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_forecasting_overlay_plot(
    actual: np.ndarray,
    lstm_pred: np.ndarray,
    transformer_pred: np.ndarray,
    output_path: Path,
) -> None:
    """Overlay actual, LSTM, and Transformer predictions on one figure."""
    limit = min(100, len(actual))
    x_axis = np.arange(limit)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(x_axis, actual[:limit], label="Actual", linewidth=2.0)
    ax.plot(x_axis, lstm_pred[:limit], label="LSTM", linewidth=1.5)
    ax.plot(x_axis, transformer_pred[:limit], label="Transformer", linewidth=1.5)
    ax.set_title("Forecasting: LSTM vs Transformer Overlay")
    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Value")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_error_distribution(errors: np.ndarray, output_path: Path, title: str) -> None:
    """Save a histogram of forecasting errors."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(errors, bins=25, color="steelblue", edgecolor="black", alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel("Absolute Error")
    ax.set_ylabel("Frequency")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_simple_bar_plot(
    values: Iterable[float],
    labels: Iterable[str],
    output_path: Path,
    title: str,
    ylabel: str,
) -> None:
    """Save a compact comparison bar chart."""
    labels = list(labels)
    values = list(values)
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, values, color=["#4C72B0", "#DD8452"])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3, axis="y")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(), f"{value:.4f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix_plot(actual: np.ndarray, predicted: np.ndarray, output_path: Path, title: str) -> None:
    """Save a confusion matrix plot with numeric cell labels."""
    labels = np.unique(np.concatenate([actual, predicted]))
    matrix = confusion_matrix(actual, predicted, labels=labels)

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color="black")

    fig.colorbar(image, ax=ax, shrink=0.85)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_class_distribution_plot(
    actual: np.ndarray,
    lstm_pred: np.ndarray,
    transformer_pred: np.ndarray,
    output_path: Path,
) -> None:
    """Compare actual and predicted class frequencies for both models."""
    labels = np.unique(np.concatenate([actual, lstm_pred, transformer_pred]))
    actual_counts = np.array([(actual == label).sum() for label in labels])
    lstm_counts = np.array([(lstm_pred == label).sum() for label in labels])
    transformer_counts = np.array([(transformer_pred == label).sum() for label in labels])

    x_axis = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x_axis - width, actual_counts, width=width, label="Actual")
    ax.bar(x_axis, lstm_counts, width=width, label="LSTM")
    ax.bar(x_axis + width, transformer_counts, width=width, label="Transformer")
    ax.set_title("Classification: Actual vs Predicted Class Distribution")
    ax.set_xlabel("Class Label")
    ax.set_ylabel("Count")
    ax.set_xticks(x_axis)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_training_loss_plot(
    lstm_history: Dict[str, List[float]],
    transformer_history: Dict[str, List[float]],
    output_path: Path,
    title: str,
) -> None:
    """Plot train and validation loss curves for both models."""
    fig, ax = plt.subplots(figsize=(10, 6))

    if lstm_history["train_loss"]:
        ax.plot(lstm_history["train_loss"], label="LSTM Train", linewidth=1.8)
    if lstm_history["val_loss"]:
        ax.plot(lstm_history["val_loss"], label="LSTM Val", linewidth=1.8, linestyle="--")
    if transformer_history["train_loss"]:
        ax.plot(transformer_history["train_loss"], label="Transformer Train", linewidth=1.8)
    if transformer_history["val_loss"]:
        ax.plot(transformer_history["val_loss"], label="Transformer Val", linewidth=1.8, linestyle="--")

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def history_to_rows(
    task: str,
    model_name: str,
    history: Dict[str, List[float]],
    source: str,
) -> List[Dict[str, object]]:
    """Convert history dictionaries to CSV-friendly rows."""
    rows: List[Dict[str, object]] = []
    max_epochs = max(len(history["train_loss"]), len(history["val_loss"]))
    for epoch_index in range(max_epochs):
        rows.append(
            {
                "task": task,
                "model": model_name,
                "epoch": epoch_index + 1,
                "train_loss": history["train_loss"][epoch_index] if epoch_index < len(history["train_loss"]) else np.nan,
                "val_loss": history["val_loss"][epoch_index] if epoch_index < len(history["val_loss"]) else np.nan,
                "source": source,
            }
        )
    return rows


def write_experiment_readme() -> None:
    """Document the new isolated experiment output folder."""
    readme_text = """# Attention, LSTM, and Transformer Comparison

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
"""
    (EXPERIMENT_DIR / "README.md").write_text(readme_text, encoding="utf-8")


def log_metrics(logger: logging.Logger, label: str, metrics: Dict[str, float]) -> None:
    """Write metric values to the log in a compact format."""
    for key, value in metrics.items():
        if pd.isna(value):
            logger.info("%s %s: skipped", label, key)
        else:
            logger.info("%s %s: %.6f", label, key, value)


def main() -> None:
    """Run the full isolated experiment."""
    create_output_directories()
    logger = setup_logger(LOG_PATH)
    set_random_seed(SEED)

    if not standardized_data_exists():
        print("Run python src/standardized_pipeline/standardize_synthetic_dataset.py first")
        logger.error("Required standardized files are missing in %s", DATA_DIR)
        return

    logger.info("Project root: %s", PROJECT_ROOT)
    logger.info("Using standardized data from: %s", DATA_DIR)
    logger.info("Experiment output directory: %s", EXPERIMENT_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device used: %s", device)
    logger.info("Random seed: %d", SEED)
    logger.info("Transformer hyperparameters: %s", TRANSFORMER_CONFIG)
    logger.info("LSTM hyperparameters: %s", LSTM_CONFIG)
    logger.info("Training hyperparameters: epochs=%d, batch_size=%d, learning_rate=%.6f, early_stopping_patience=%d", EPOCHS, BATCH_SIZE, LEARNING_RATE, EARLY_STOPPING_PATIENCE)

    data = load_standardized_data(logger)
    loaders = build_dataloaders(data)

    forecast_input_size = data["forecast_X_train"].shape[2]
    class_input_size = data["class_X_train"].shape[2]
    num_classes = int(np.max(data["class_y_train"])) + 1

    logger.info("Forecast feature count: %d", forecast_input_size)
    logger.info("Classification feature count: %d", class_input_size)
    logger.info("Classification class count: %d", num_classes)

    forecast_lstm = LSTMRegressor(input_size=forecast_input_size, **LSTM_CONFIG).to(device)
    class_lstm = LSTMClassifier(input_size=class_input_size, num_classes=num_classes, **LSTM_CONFIG).to(device)
    forecast_transformer = AttentionTimeSeriesTransformerRegressor(input_dim=forecast_input_size, **TRANSFORMER_CONFIG).to(device)
    class_transformer = AttentionTimeSeriesTransformerClassifier(input_dim=class_input_size, num_classes=num_classes, **TRANSFORMER_CONFIG).to(device)

    logger.info("Forecast LSTM parameter count: %d", sum(parameter.numel() for parameter in forecast_lstm.parameters()))
    logger.info("Classification LSTM parameter count: %d", sum(parameter.numel() for parameter in class_lstm.parameters()))
    logger.info("Forecast Transformer parameter count: %d", sum(parameter.numel() for parameter in forecast_transformer.parameters()))
    logger.info("Classification Transformer parameter count: %d", sum(parameter.numel() for parameter in class_transformer.parameters()))

    forecast_lstm_checkpoint = EXPERIMENT_DIR / "checkpoints" / "lstm_forecasting.pt"
    class_lstm_checkpoint = EXPERIMENT_DIR / "checkpoints" / "lstm_classification.pt"
    forecast_transformer_checkpoint = EXPERIMENT_DIR / "checkpoints" / "attention_transformer_forecasting.pt"
    class_transformer_checkpoint = EXPERIMENT_DIR / "checkpoints" / "attention_transformer_classification.pt"

    forecast_lstm, forecast_lstm_history, forecast_lstm_early_stopped = train_model(
        model=forecast_lstm,
        train_loader=loaders["forecast_train"],
        val_loader=loaders["forecast_val"],
        loss_function=nn.MSELoss(),
        device=device,
        logger=logger,
        checkpoint_path=forecast_lstm_checkpoint,
        label="Forecasting LSTM",
    )
    class_lstm, class_lstm_history, class_lstm_early_stopped = train_model(
        model=class_lstm,
        train_loader=loaders["class_train"],
        val_loader=loaders["class_val"],
        loss_function=nn.CrossEntropyLoss(),
        device=device,
        logger=logger,
        checkpoint_path=class_lstm_checkpoint,
        label="Classification LSTM",
    )

    forecast_transformer_loaded, forecast_transformer_history = try_load_compatible_transformer(
        model=forecast_transformer,
        previous_checkpoint=PREVIOUS_TRANSFORMER_DIR / "checkpoints" / "best_transformer_forecasting.pt",
        experiment_checkpoint=forecast_transformer_checkpoint,
        task_name="forecasting",
        device=device,
        logger=logger,
    )
    if forecast_transformer_loaded:
        forecast_transformer_early_stopped = False
        logger.info("Forecasting Transformer reused a compatible previous checkpoint.")
    else:
        forecast_transformer, forecast_transformer_history, forecast_transformer_early_stopped = train_model(
            model=forecast_transformer,
            train_loader=loaders["forecast_train"],
            val_loader=loaders["forecast_val"],
            loss_function=nn.MSELoss(),
            device=device,
            logger=logger,
            checkpoint_path=forecast_transformer_checkpoint,
            label="Forecasting Transformer",
        )

    class_transformer_loaded, class_transformer_history = try_load_compatible_transformer(
        model=class_transformer,
        previous_checkpoint=PREVIOUS_TRANSFORMER_DIR / "checkpoints" / "best_transformer_classification.pt",
        experiment_checkpoint=class_transformer_checkpoint,
        task_name="classification",
        device=device,
        logger=logger,
    )
    if class_transformer_loaded:
        class_transformer_early_stopped = False
        logger.info("Classification Transformer reused a compatible previous checkpoint.")
    else:
        class_transformer, class_transformer_history, class_transformer_early_stopped = train_model(
            model=class_transformer,
            train_loader=loaders["class_train"],
            val_loader=loaders["class_val"],
            loss_function=nn.CrossEntropyLoss(),
            device=device,
            logger=logger,
            checkpoint_path=class_transformer_checkpoint,
            label="Classification Transformer",
        )

    logger.info("Forecasting LSTM early stopped: %s", forecast_lstm_early_stopped)
    logger.info("Classification LSTM early stopped: %s", class_lstm_early_stopped)
    logger.info("Forecasting Transformer early stopped: %s", forecast_transformer_early_stopped)
    logger.info("Classification Transformer early stopped: %s", class_transformer_early_stopped)

    forecast_lstm_metrics, forecast_lstm_predictions = evaluate_forecasting_model(forecast_lstm, loaders["forecast_test"], device)
    forecast_transformer_metrics, forecast_transformer_predictions = evaluate_forecasting_model(forecast_transformer, loaders["forecast_test"], device)
    class_lstm_metrics, class_lstm_predictions, class_actual, class_lstm_pred = evaluate_classification_model(class_lstm, loaders["class_test"], device)
    class_transformer_metrics, class_transformer_predictions, _, class_transformer_pred = evaluate_classification_model(class_transformer, loaders["class_test"], device)

    log_metrics(logger, "Forecasting LSTM", forecast_lstm_metrics)
    log_metrics(logger, "Forecasting Transformer", forecast_transformer_metrics)
    log_metrics(logger, "Classification LSTM", class_lstm_metrics)
    log_metrics(logger, "Classification Transformer", class_transformer_metrics)

    forecast_results_df = pd.DataFrame(
        [
            {"model": "LSTM", **forecast_lstm_metrics},
            {"model": "Transformer", **forecast_transformer_metrics},
        ]
    )
    class_results_df = pd.DataFrame(
        [
            {"model": "LSTM", **class_lstm_metrics},
            {"model": "Transformer", **class_transformer_metrics},
        ]
    )

    history_rows = []
    history_rows.extend(history_to_rows("forecasting", "LSTM", forecast_lstm_history, "trained_in_experiment"))
    history_rows.extend(
        history_to_rows(
            "forecasting",
            "Transformer",
            forecast_transformer_history,
            "loaded_previous_checkpoint" if forecast_transformer_loaded else "trained_in_experiment",
        )
    )
    history_rows.extend(history_to_rows("classification", "LSTM", class_lstm_history, "trained_in_experiment"))
    history_rows.extend(
        history_to_rows(
            "classification",
            "Transformer",
            class_transformer_history,
            "loaded_previous_checkpoint" if class_transformer_loaded else "trained_in_experiment",
        )
    )
    history_df = pd.DataFrame(history_rows)

    forecast_results_df.to_csv(EXPERIMENT_DIR / "tables" / "forecasting_lstm_vs_transformer_results.csv", index=False)
    class_results_df.to_csv(EXPERIMENT_DIR / "tables" / "classification_lstm_vs_transformer_results.csv", index=False)
    history_df.to_csv(EXPERIMENT_DIR / "tables" / "training_history_lstm_vs_transformer.csv", index=False)

    forecast_lstm_predictions.to_csv(EXPERIMENT_DIR / "predictions" / "forecasting_lstm_predictions.csv", index=False)
    forecast_transformer_predictions.to_csv(EXPERIMENT_DIR / "predictions" / "forecasting_transformer_predictions.csv", index=False)
    class_lstm_predictions.to_csv(EXPERIMENT_DIR / "predictions" / "classification_lstm_predictions.csv", index=False)
    class_transformer_predictions.to_csv(EXPERIMENT_DIR / "predictions" / "classification_transformer_predictions.csv", index=False)

    save_simple_bar_plot(
        values=[forecast_lstm_metrics["MAE"], forecast_transformer_metrics["MAE"]],
        labels=["LSTM", "Transformer"],
        output_path=EXPERIMENT_DIR / "plots" / "forecasting_mae_comparison.png",
        title="Forecasting MAE Comparison",
        ylabel="MAE",
    )
    save_simple_bar_plot(
        values=[forecast_lstm_metrics["RMSE"], forecast_transformer_metrics["RMSE"]],
        labels=["LSTM", "Transformer"],
        output_path=EXPERIMENT_DIR / "plots" / "forecasting_rmse_comparison.png",
        title="Forecasting RMSE Comparison",
        ylabel="RMSE",
    )
    save_forecasting_predictions_plot(
        forecast_lstm_predictions,
        EXPERIMENT_DIR / "plots" / "forecasting_lstm_actual_vs_predicted.png",
        "Forecasting LSTM: Actual vs Predicted",
    )
    save_forecasting_predictions_plot(
        forecast_transformer_predictions,
        EXPERIMENT_DIR / "plots" / "forecasting_transformer_actual_vs_predicted.png",
        "Forecasting Transformer: Actual vs Predicted",
    )
    save_forecasting_overlay_plot(
        actual=forecast_lstm_predictions["actual"].to_numpy(),
        lstm_pred=forecast_lstm_predictions["predicted"].to_numpy(),
        transformer_pred=forecast_transformer_predictions["predicted"].to_numpy(),
        output_path=EXPERIMENT_DIR / "plots" / "forecasting_lstm_vs_transformer_overlay.png",
    )
    save_error_distribution(
        forecast_lstm_predictions["absolute_error"].to_numpy(),
        EXPERIMENT_DIR / "plots" / "forecasting_error_distribution_lstm.png",
        "Forecasting LSTM Error Distribution",
    )
    save_error_distribution(
        forecast_transformer_predictions["absolute_error"].to_numpy(),
        EXPERIMENT_DIR / "plots" / "forecasting_error_distribution_transformer.png",
        "Forecasting Transformer Error Distribution",
    )

    save_simple_bar_plot(
        values=[class_lstm_metrics["accuracy"], class_transformer_metrics["accuracy"]],
        labels=["LSTM", "Transformer"],
        output_path=EXPERIMENT_DIR / "plots" / "classification_accuracy_comparison.png",
        title="Classification Accuracy Comparison",
        ylabel="Accuracy",
    )
    save_simple_bar_plot(
        values=[class_lstm_metrics["f1_score"], class_transformer_metrics["f1_score"]],
        labels=["LSTM", "Transformer"],
        output_path=EXPERIMENT_DIR / "plots" / "classification_f1_comparison.png",
        title="Classification F1 Comparison",
        ylabel="F1-score",
    )
    save_confusion_matrix_plot(
        actual=class_actual,
        predicted=class_lstm_pred,
        output_path=EXPERIMENT_DIR / "plots" / "classification_lstm_confusion_matrix.png",
        title="Classification LSTM Confusion Matrix",
    )
    save_confusion_matrix_plot(
        actual=class_actual,
        predicted=class_transformer_pred,
        output_path=EXPERIMENT_DIR / "plots" / "classification_transformer_confusion_matrix.png",
        title="Classification Transformer Confusion Matrix",
    )
    save_class_distribution_plot(
        actual=class_actual,
        lstm_pred=class_lstm_pred,
        transformer_pred=class_transformer_pred,
        output_path=EXPERIMENT_DIR / "plots" / "classification_lstm_vs_transformer_class_distribution.png",
    )

    save_training_loss_plot(
        lstm_history=forecast_lstm_history,
        transformer_history=forecast_transformer_history,
        output_path=EXPERIMENT_DIR / "plots" / "forecasting_training_loss_lstm_vs_transformer.png",
        title="Forecasting Training Loss: LSTM vs Transformer",
    )
    save_training_loss_plot(
        lstm_history=class_lstm_history,
        transformer_history=class_transformer_history,
        output_path=EXPERIMENT_DIR / "plots" / "classification_training_loss_lstm_vs_transformer.png",
        title="Classification Training Loss: LSTM vs Transformer",
    )

    create_attention_artifacts(forecast_transformer, loaders["forecast_test"], device, "forecasting", logger)
    create_attention_artifacts(class_transformer, loaders["class_test"], device, "classification", logger)

    write_experiment_readme()

    saved_paths = [
        EXPERIMENT_DIR / "tables" / "forecasting_lstm_vs_transformer_results.csv",
        EXPERIMENT_DIR / "tables" / "classification_lstm_vs_transformer_results.csv",
        EXPERIMENT_DIR / "tables" / "training_history_lstm_vs_transformer.csv",
        EXPERIMENT_DIR / "predictions" / "forecasting_lstm_predictions.csv",
        EXPERIMENT_DIR / "predictions" / "forecasting_transformer_predictions.csv",
        EXPERIMENT_DIR / "predictions" / "classification_lstm_predictions.csv",
        EXPERIMENT_DIR / "predictions" / "classification_transformer_predictions.csv",
        EXPERIMENT_DIR / "attention" / "forecasting_average_attention_heatmap.png",
        EXPERIMENT_DIR / "attention" / "classification_average_attention_heatmap.png",
        EXPERIMENT_DIR / "README.md",
    ]
    for saved_path in saved_paths:
        logger.info("Saved output path: %s", saved_path)

    logger.info("Experiment completed successfully.")


if __name__ == "__main__":
    main()
