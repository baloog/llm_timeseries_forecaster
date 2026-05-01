"""Generate a detailed Markdown summary of all experiment artifacts in outputs/."""

from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SUMMARY_REPORT_PATH = OUTPUTS_DIR / "OUTPUTS_SUMMARY_REPORT.md"
PRESENTATION_NOTES_PATH = OUTPUTS_DIR / "PRESENTATION_NOTES.md"

CSV_EXTENSIONS = {".csv"}
TEXT_EXTENSIONS = {".txt", ".log", ".md"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
METRIC_KEYWORDS = ["accuracy", "f1", "f1-score", "f1_score", "mae", "rmse", "mape", "precision", "recall", "mse"]

KNOWN_FOLDER_DESCRIPTIONS = {
    "plots": "Root-level benchmark visualizations for the original synthetic baseline runs.",
    "tables": "Root-level synthetic benchmark metric tables and JSON summaries.",
    "logs": "Root-level benchmark execution logs.",
    "checkpoints": "Saved model checkpoints when available.",
    "shap": "SHAP-based interpretability artifacts for synthetic classification.",
    "real_weather": "Extension of the benchmark to the real weather + electricity dataset.",
    "prompt_experiments_synthetic": "Isolated zero-shot, few-shot, and chain-of-thought prompt experiments on synthetic data.",
    "improved_prompt_methods": "Improved prompt heuristics and their result artifacts.",
    "standardized_synthetic_pipeline": "Chronological split and normalization pipeline for the synthetic dataset.",
    "transformer_synthetic": "Synthetic Transformer training, evaluation, and visualization outputs.",
    "attention_lstm_transformer_comparison": "Attention-enabled Transformer vs standalone LSTM comparison outputs.",
    "synthetic_data_visualization": "Dataset visualization module for understanding synthetic waveform structure.",
}


def print_status(message: str) -> None:
    """Print a clear status line to the terminal."""
    print(message)


def relative_to_outputs(path: Path) -> str:
    """Return an outputs-relative POSIX path for Markdown links."""
    return path.relative_to(OUTPUTS_DIR).as_posix()


def scan_outputs_tree(outputs_dir: Path) -> Dict[str, object]:
    """Scan the full outputs tree and collect supported artifact types."""
    all_directories = [path for path in outputs_dir.rglob("*") if path.is_dir()]
    top_level_directories = sorted([path for path in outputs_dir.iterdir() if path.is_dir()], key=lambda p: p.name.lower())
    all_files = [path for path in outputs_dir.rglob("*") if path.is_file()]

    csv_files = sorted([path for path in all_files if path.suffix.lower() in CSV_EXTENSIONS], key=lambda p: p.as_posix().lower())
    text_files = sorted([path for path in all_files if path.suffix.lower() in TEXT_EXTENSIONS], key=lambda p: p.as_posix().lower())
    image_files = sorted([path for path in all_files if path.suffix.lower() in IMAGE_EXTENSIONS], key=lambda p: p.as_posix().lower())

    files_by_top_level: Dict[str, List[Path]] = defaultdict(list)
    for path in all_files:
        rel_parts = path.relative_to(outputs_dir).parts
        top_level = rel_parts[0] if rel_parts else "outputs"
        files_by_top_level[top_level].append(path)

    return {
        "all_directories": all_directories,
        "top_level_directories": top_level_directories,
        "all_files": all_files,
        "csv_files": csv_files,
        "text_files": text_files,
        "image_files": image_files,
        "files_by_top_level": files_by_top_level,
    }


def safe_read_text(path: Path) -> Dict[str, object]:
    """Read a text file without crashing the report generator."""
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        excerpt = lines[:6]
        return {"path": path, "ok": True, "line_count": len(text.splitlines()), "excerpt": excerpt}
    except Exception as error:  # pragma: no cover - defensive
        return {"path": path, "ok": False, "error": str(error), "line_count": 0, "excerpt": []}


def normalize_metric_key(name: str) -> str:
    """Normalize metric labels so mixed naming styles compare cleanly."""
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def extract_key_metrics(df: pd.DataFrame) -> Dict[str, object]:
    """Extract common benchmark metrics from a dataframe when possible."""
    metrics: Dict[str, object] = {}
    lower_columns = {column.lower(): column for column in df.columns}

    # Handle the common two-column metric/value layout.
    if "metric" in lower_columns and "value" in lower_columns:
        metric_column = lower_columns["metric"]
        value_column = lower_columns["value"]
        for _, row in df.iterrows():
            metric_name = normalize_metric_key(str(row[metric_column]))
            if metric_name in {normalize_metric_key(keyword) for keyword in METRIC_KEYWORDS}:
                metrics[metric_name] = row[value_column]
        return metrics

    metric_columns = []
    for column in df.columns:
        normalized = normalize_metric_key(column)
        if normalized in {normalize_metric_key(keyword) for keyword in METRIC_KEYWORDS}:
            metric_columns.append(column)

    if metric_columns:
        if len(df) == 1:
            first_row = df.iloc[0]
            for column in metric_columns:
                metrics[normalize_metric_key(column)] = first_row[column]
        else:
            identifier_columns = [col for col in df.columns if normalize_metric_key(col) in {"method", "model", "strategy"}]
            if identifier_columns:
                identifier = identifier_columns[0]
                row_summaries = []
                for _, row in df.iterrows():
                    metric_parts = []
                    for column in metric_columns:
                        value = row[column]
                        if pd.notna(value):
                            metric_parts.append(f"{column}={value}")
                    row_summaries.append(f"{row[identifier]}: " + ", ".join(metric_parts))
                metrics["row_summaries"] = row_summaries
            else:
                for column in metric_columns:
                    series = df[column]
                    if pd.api.types.is_numeric_dtype(series):
                        metrics[normalize_metric_key(column)] = series.iloc[0] if len(series) == 1 else series.mean()

    return metrics


def safe_read_csv(path: Path) -> Dict[str, object]:
    """Load a CSV file and return a robust summary."""
    try:
        df = pd.read_csv(path)
        preview = df.head(3).to_string(index=False) if not df.empty else "(empty dataframe)"
        summary = {
            "path": path,
            "ok": True,
            "shape": df.shape,
            "columns": list(df.columns),
            "preview": preview,
            "key_metrics": extract_key_metrics(df),
            "dataframe": df,
        }
        return summary
    except Exception as error:  # pragma: no cover - defensive
        return {
            "path": path,
            "ok": False,
            "error": str(error),
            "shape": None,
            "columns": [],
            "preview": "",
            "key_metrics": {},
            "dataframe": None,
        }


def interpret_image_from_name(path: Path) -> str:
    """Provide a human-readable interpretation from an image filename."""
    name = path.stem.lower()
    full_name = path.name.lower()

    if "confusion_matrix" in name:
        return "This confusion matrix visualizes which classes were predicted correctly and where misclassifications concentrate."
    if "accuracy_comparison" in name:
        return "This accuracy comparison plot highlights relative classification performance across methods."
    if "f1_comparison" in name:
        return "This F1 comparison plot shows which classifier balances precision and recall most effectively."
    if "actual_vs_predicted" in name:
        return "This forecasting plot shows how closely predictions track the true sequence or target values."
    if "error_distribution" in name:
        return "This error distribution plot shows whether forecasting mistakes are tightly concentrated or broadly spread."
    if "loss_curve" in name or "training_loss" in name:
        return "This learning-curve plot shows optimization behavior, convergence, and potential overfitting or underfitting."
    if "attention" in name and "heatmap" in name:
        return "This attention heatmap shows which timesteps the Transformer focuses on when processing the sequence."
    if "attention_importance" in name:
        return "This attention-importance plot highlights which timesteps receive the strongest average attention."
    if "shap" in full_name:
        return "This SHAP visualization highlights globally important timesteps or features for the model's decisions."
    if "class_distribution" in name:
        return "This class-distribution chart shows label balance or predicted class balance across the dataset."
    if "class_mean_patterns" in name:
        return "This class mean pattern plot shows the average waveform shape for each synthetic class."
    if "class_variability_patterns" in name:
        return "This variability plot shows class means plus within-class spread over time."
    if "target_distribution" in name:
        return "This target-distribution plot shows the spread and skew of forecasting targets."
    if "sequence_heatmap" in name:
        return "This sequence heatmap reveals broad time-series structure across many samples at once."
    if "random_sequences" in name or re.match(r"class_\d+_sequences", name):
        return "This waveform plot provides qualitative intuition about how sample sequences vary over time."
    if "overlay" in name:
        return "This overlay plot directly compares two models against the same ground-truth forecasting trajectory."
    if "mae_comparison" in name or "rmse_comparison" in name:
        return "This comparison chart summarizes relative forecasting error between competing methods."
    if "trend_distribution" in name:
        return "This trend-distribution plot summarizes how sequence-level slopes vary across the dataset."
    if "input_vs_target" in name:
        return "This plot shows the forecasting window alongside the next-step target to clarify the prediction task."
    return "This image is part of the experiment artifact set and provides additional visual context."


def markdown_for_image(path: Path) -> str:
    """Create a Markdown image reference relative to outputs/."""
    return f"![{path.stem}]({relative_to_outputs(path)})"


def summarize_top_level_folder(name: str, files: List[Path]) -> str:
    """Summarize what a top-level outputs folder contains."""
    counts = {"csv": 0, "images": 0, "text": 0, "other": 0}
    for path in files:
        suffix = path.suffix.lower()
        if suffix in CSV_EXTENSIONS:
            counts["csv"] += 1
        elif suffix in IMAGE_EXTENSIONS:
            counts["images"] += 1
        elif suffix in TEXT_EXTENSIONS:
            counts["text"] += 1
        else:
            counts["other"] += 1

    description = KNOWN_FOLDER_DESCRIPTIONS.get(name, "Experiment or support artifacts stored under outputs/.")
    return (
        f"- `{name}/`: {description} "
        f"Contains {len(files)} files "
        f"({counts['csv']} CSV, {counts['images']} images, {counts['text']} text/log/Markdown, {counts['other']} other)."
    )


def get_summary_by_relative_path(csv_summaries: Dict[str, Dict[str, object]], relative_path: str) -> Dict[str, object] | None:
    """Fetch a CSV summary by its outputs-relative path."""
    return csv_summaries.get(relative_path.replace("\\", "/"))


def get_text_summary(text_summaries: Dict[str, Dict[str, object]], relative_path: str) -> Dict[str, object] | None:
    """Fetch a text summary by outputs-relative path."""
    return text_summaries.get(relative_path.replace("\\", "/"))


def find_images(image_paths: List[Path], prefix: str) -> List[Path]:
    """Return images beneath an outputs-relative folder prefix."""
    normalized = prefix.strip("/").replace("\\", "/")
    return [path for path in image_paths if relative_to_outputs(path).startswith(normalized)]


def format_metric_value(value: object) -> str:
    """Format metric values consistently for markdown."""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}"
    return str(value)


def describe_metric_summary(summary: Dict[str, object] | None) -> List[str]:
    """Convert a CSV summary into concise metric bullets."""
    if not summary or not summary.get("ok"):
        return []

    bullets: List[str] = []
    key_metrics = summary.get("key_metrics", {})
    path = relative_to_outputs(summary["path"])
    shape = summary["shape"]
    columns = ", ".join(summary["columns"])
    bullets.append(f"- `{path}`: shape={shape}, columns=[{columns}]")

    if key_metrics:
        row_summaries = key_metrics.get("row_summaries", [])
        if row_summaries:
            for row_summary in row_summaries[:5]:
                bullets.append(f"- `{path}` metrics: {row_summary}")
        else:
            metric_parts = []
            for metric_name, metric_value in key_metrics.items():
                metric_parts.append(f"{metric_name}={format_metric_value(metric_value)}")
            bullets.append(f"- `{path}` key metrics: " + ", ".join(metric_parts))

    preview = summary.get("preview", "")
    if preview:
        bullets.append(f"- `{path}` preview:\n```text\n{preview}\n```")

    return bullets


def describe_text_summary(summary: Dict[str, object] | None) -> List[str]:
    """Convert a text/log/Markdown summary into concise bullets."""
    if not summary:
        return []
    path = relative_to_outputs(summary["path"])
    if not summary.get("ok"):
        return [f"- `{path}` could not be read: {summary.get('error', 'unknown error')}"]

    bullets = [f"- `{path}`: {summary['line_count']} lines."]
    if summary["excerpt"]:
        excerpt = "\n".join(summary["excerpt"])
        bullets.append(f"- `{path}` excerpt:\n```text\n{excerpt}\n```")
    return bullets


def describe_images(image_paths: Iterable[Path]) -> List[str]:
    """Create Markdown bullet points and embeds for a collection of images."""
    blocks: List[str] = []
    for path in image_paths:
        rel_path = relative_to_outputs(path)
        blocks.append(f"- `{rel_path}`: {interpret_image_from_name(path)}")
        blocks.append(markdown_for_image(path))
    return blocks


def get_best_row(df: pd.DataFrame, metric_column: str, larger_is_better: bool) -> pd.Series | None:
    """Return the best row by metric when the column exists and is numeric."""
    if metric_column not in df.columns or df.empty:
        return None
    series = pd.to_numeric(df[metric_column], errors="coerce")
    if series.isna().all():
        return None
    index = series.idxmax() if larger_is_better else series.idxmin()
    return df.loc[index]


def build_project_overview() -> List[str]:
    """Build the top project overview section."""
    return [
        "# Output Summary Report",
        "",
        "## 1. Project Overview",
        "This project benchmarks time-series forecasting and classification using a broad mix of approaches and supporting analyses.",
        "",
        "- LSTM classical neural baseline",
        "- Direct Query heuristic prompting",
        "- Prompt Design variants",
        "- Tokenization-based methods",
        "- Zero-shot / Few-shot / Chain-of-thought prompt experiments",
        "- Improved prompt methods",
        "- SHAP interpretability",
        "- Transformer models on standardized synthetic data",
        "- Attention-based interpretability for Transformer decisions",
        "- Real weather/electricity dataset extension",
        "- Synthetic dataset visualization for presentation and intuition",
        "",
    ]


def build_folder_map_section(scan: Dict[str, object]) -> List[str]:
    """Build the folder map section from the recursive scan."""
    lines = ["## 2. Folder Map"]
    top_level_directories: List[Path] = scan["top_level_directories"]  # type: ignore[assignment]
    files_by_top_level: Dict[str, List[Path]] = scan["files_by_top_level"]  # type: ignore[assignment]
    lines.append(f"The `outputs/` tree contains {len(top_level_directories)} top-level folders and {len(scan['all_directories'])} folders in total when scanned recursively.")
    lines.append("")

    for directory in top_level_directories:
        lines.append(summarize_top_level_folder(directory.name, files_by_top_level.get(directory.name, [])))

    lines.append("")
    return lines


def build_synthetic_visualization_section(csv_summaries: Dict[str, Dict[str, object]], text_summaries: Dict[str, Dict[str, object]], image_paths: List[Path]) -> List[str]:
    """Summarize outputs/synthetic_data_visualization/."""
    lines = ["## 3. Synthetic Dataset Visualization"]
    summary = get_summary_by_relative_path(csv_summaries, "synthetic_data_visualization/tables/data_summary.csv")

    lines.append("This module provides a presentation-quality visual explanation of the synthetic dataset structure before modeling.")
    lines.append("")
    if summary and summary.get("ok"):
        df = summary["dataframe"]
        class_row = df.loc[df["dataset_name"] == "classification_sequences"].iloc[0]
        forecast_row = df.loc[df["dataset_name"] == "forecasting_windows"].iloc[0]
        lines.append(
            f"- Classification visualization covers {int(class_row['number_of_samples'])} sequences of length {int(class_row['sequence_length'])} "
            f"with mean {class_row['mean']:.4f} and std {class_row['std']:.4f}."
        )
        lines.append(
            f"- Forecasting visualization covers {int(forecast_row['number_of_samples'])} rolling windows of length {int(forecast_row['sequence_length'])}, "
            f"showing the next-step prediction setup clearly."
        )

    lines.extend(describe_metric_summary(summary))
    lines.append("- The class distribution plot shows whether the synthetic classes are balanced.")
    lines.append("- The class mean pattern and variability plots show that each class carries a distinctive waveform signature rather than random noise.")
    lines.append("- The random sequence and per-class sequence plots make it easy to see oscillatory, pulse-like, and ramp-like behaviors.")
    lines.append("- The forecasting input-vs-target plot clarifies that the forecasting task predicts the next value after a 50-step history.")
    lines.append("- The sequence heatmap shows global sample-to-sample temporal structure, while the slope histogram summarizes trend diversity.")
    lines.append("")
    lines.extend(describe_text_summary(get_text_summary(text_summaries, "synthetic_data_visualization/logs/visualization.log")))
    lines.append("")
    lines.extend(describe_images(find_images(image_paths, "synthetic_data_visualization/plots")))
    lines.append("")
    return lines


def build_baseline_benchmark_section(csv_summaries: Dict[str, Dict[str, object]], image_paths: List[Path]) -> List[str]:
    """Summarize root synthetic baseline outputs/plots and outputs/tables."""
    lines = ["## 4. Baseline Benchmark Results"]
    forecast_results = get_summary_by_relative_path(csv_summaries, "tables/forecasting_results.csv")
    class_lstm = get_summary_by_relative_path(csv_summaries, "tables/classification_lstm_metrics.csv")
    class_direct = get_summary_by_relative_path(csv_summaries, "tables/classification_direct_query_metrics.csv")
    class_prompt = get_summary_by_relative_path(csv_summaries, "tables/classification_prompt_design_metrics.csv")
    class_token = get_summary_by_relative_path(csv_summaries, "tables/classification_tokenization_metrics.csv")

    lines.append("The root benchmark outputs summarize the original synthetic comparisons across LSTM, direct_query, prompt_design, and tokenization.")
    lines.append("")
    if forecast_results and forecast_results.get("ok"):
        df = forecast_results["dataframe"]
        best_mae = get_best_row(df, "mae", larger_is_better=False)
        if best_mae is not None:
            lines.append(
                f"- In `outputs/tables/forecasting_results.csv`, `{best_mae['Method']}` achieved the lowest MAE at {best_mae['mae']:.4f} "
                f"with RMSE {best_mae['rmse']:.4f}."
            )
    lines.append("- On synthetic classification, both the LSTM and tokenization baselines reached perfect accuracy in their saved metric tables.")
    lines.append("- Direct Query remained strong on synthetic classification at roughly 97% accuracy, while Prompt Design was weaker at roughly 77%.")
    lines.append("- These baseline results suggest the synthetic classification task is separable for strong sequence models or effective heuristics, while forecasting performance is more method-sensitive.")
    lines.append("")

    for relative_path in [
        "tables/forecasting_results.csv",
        "tables/forecasting_lstm_metrics.csv",
        "tables/forecasting_direct_query_metrics.csv",
        "tables/forecasting_prompt_design_metrics.csv",
        "tables/forecasting_tokenization_metrics.csv",
        "tables/classification_lstm_metrics.csv",
        "tables/classification_direct_query_metrics.csv",
        "tables/classification_prompt_design_metrics.csv",
        "tables/classification_tokenization_metrics.csv",
    ]:
        lines.extend(describe_metric_summary(get_summary_by_relative_path(csv_summaries, relative_path)))

    lines.append("")
    lines.extend(describe_images(find_images(image_paths, "plots")))
    lines.append("")
    return lines


def build_real_weather_section(csv_summaries: Dict[str, Dict[str, object]], text_summaries: Dict[str, Dict[str, object]], image_paths: List[Path]) -> List[str]:
    """Summarize outputs/real_weather/."""
    lines = ["## 5. Real Weather Dataset Extension"]
    lines.append("The real-weather extension moves beyond synthetic data and applies the framework to a noisier multivariate weather + electricity dataset.")
    lines.append("")

    forecasting_rows = []
    classification_rows = []
    for relative_path in [
        "real_weather/tables/forecasting_direct_query_metrics.csv",
        "real_weather/tables/forecasting_lstm_metrics.csv",
        "real_weather/tables/forecasting_prompt_design_metrics.csv",
        "real_weather/tables/forecasting_tokenization_metrics.csv",
    ]:
        summary = get_summary_by_relative_path(csv_summaries, relative_path)
        if summary and summary.get("ok"):
            metrics = summary["key_metrics"]
            method_name = Path(relative_path).stem.replace("_metrics", "")
            forecasting_rows.append((method_name, metrics))

    for relative_path in [
        "real_weather/tables/classification_direct_query_metrics.csv",
        "real_weather/tables/classification_lstm_metrics.csv",
        "real_weather/tables/classification_prompt_design_metrics.csv",
        "real_weather/tables/classification_tokenization_metrics.csv",
    ]:
        summary = get_summary_by_relative_path(csv_summaries, relative_path)
        if summary and summary.get("ok"):
            metrics = summary["key_metrics"]
            method_name = Path(relative_path).stem.replace("_metrics", "")
            classification_rows.append((method_name, metrics))

    if forecasting_rows:
        best_forecasting = min(forecasting_rows, key=lambda item: float(item[1].get("mae", np.inf)))
        lines.append(
            f"- For real-data forecasting, `{best_forecasting[0]}` achieved the lowest saved MAE at {float(best_forecasting[1].get('mae', np.nan)):.4f}."
        )
    if classification_rows:
        best_classification = max(classification_rows, key=lambda item: float(item[1].get("accuracy", -np.inf)))
        lines.append(
            f"- For real-data classification, `{best_classification[0]}` achieved the highest saved accuracy at {float(best_classification[1].get('accuracy', np.nan)):.4f}."
        )
    lines.append("- Compared with the synthetic setting, the real-data metrics are visibly lower and the plots reflect a harder, noisier problem.")
    lines.append("- The confusion matrices and actual-vs-predicted plots are especially useful here because they show where simple heuristics degrade under realistic variability.")
    lines.append("")

    for relative_path in [
        "real_weather/tables/forecasting_direct_query_metrics.csv",
        "real_weather/tables/forecasting_lstm_metrics.csv",
        "real_weather/tables/forecasting_prompt_design_metrics.csv",
        "real_weather/tables/forecasting_tokenization_metrics.csv",
        "real_weather/tables/classification_direct_query_metrics.csv",
        "real_weather/tables/classification_lstm_metrics.csv",
        "real_weather/tables/classification_prompt_design_metrics.csv",
        "real_weather/tables/classification_tokenization_metrics.csv",
    ]:
        lines.extend(describe_metric_summary(get_summary_by_relative_path(csv_summaries, relative_path)))

    lines.append("")
    lines.extend(describe_text_summary(get_text_summary(text_summaries, "real_weather/logs/real_weather_benchmark.log")))
    lines.extend(describe_text_summary(get_text_summary(text_summaries, "real_weather/logs/run_output.txt")))
    lines.append("")
    lines.extend(describe_images(find_images(image_paths, "real_weather/plots")))
    lines.append("")
    return lines


def build_prompt_experiments_section(csv_summaries: Dict[str, Dict[str, object]], text_summaries: Dict[str, Dict[str, object]], image_paths: List[Path]) -> List[str]:
    """Summarize outputs/prompt_experiments_synthetic/."""
    lines = ["## 6. Prompt Engineering Experiments"]
    forecast_summary = get_summary_by_relative_path(csv_summaries, "prompt_experiments_synthetic/tables/prompt_forecasting_results.csv")
    class_summary = get_summary_by_relative_path(csv_summaries, "prompt_experiments_synthetic/tables/prompt_classification_results.csv")

    lines.append("These isolated prompt experiments compare zero-shot, few-shot, and chain-of-thought strategies on synthetic forecasting and classification.")
    lines.append("")
    if forecast_summary and forecast_summary.get("ok"):
        df = forecast_summary["dataframe"]
        best_row = get_best_row(df, "mae", larger_is_better=False)
        if best_row is not None:
            lines.append(
                f"- For forecasting, `{best_row['strategy']}` produced the lowest MAE at {best_row['mae']:.4f}, "
                f"suggesting this prompting logic tracked trend structure best."
            )
    if class_summary and class_summary.get("ok"):
        df = class_summary["dataframe"]
        best_row = get_best_row(df, "accuracy", larger_is_better=True)
        worst_row = get_best_row(df, "accuracy", larger_is_better=False)
        if best_row is not None and worst_row is not None:
            lines.append(
                f"- For classification, the best saved accuracy was `{best_row['strategy']}` at {best_row['accuracy']:.4f}, "
                f"while `{worst_row['strategy']}` dropped to {worst_row['accuracy']:.4f}."
            )
    lines.append("- Overall, these prompt-only synthetic experiments are interpretable but materially weaker than the best neural sequence models.")
    lines.append("- The confusion matrices and class-distribution plots help reveal class collapse and unstable decision boundaries across prompt strategies.")
    lines.append("")

    lines.extend(describe_metric_summary(forecast_summary))
    lines.extend(describe_metric_summary(class_summary))
    lines.append("")
    lines.extend(describe_text_summary(get_text_summary(text_summaries, "prompt_experiments_synthetic/README.md")))
    lines.extend(describe_text_summary(get_text_summary(text_summaries, "prompt_experiments_synthetic/logs/synthetic_prompt_experiments.log")))
    lines.append("")
    lines.extend(describe_images(find_images(image_paths, "prompt_experiments_synthetic/plots")))
    lines.append("")
    return lines


def build_improved_prompt_section(csv_summaries: Dict[str, Dict[str, object]], text_summaries: Dict[str, Dict[str, object]], image_paths: List[Path]) -> List[str]:
    """Summarize outputs/improved_prompt_methods/."""
    lines = ["## 7. Improved Prompt Methods"]
    forecast_summary = get_summary_by_relative_path(csv_summaries, "improved_prompt_methods/tables/improved_forecasting_results.csv")
    class_summary = get_summary_by_relative_path(csv_summaries, "improved_prompt_methods/tables/improved_classification_results.csv")

    lines.append("The improved prompt folder evaluates whether revised prompt logic fixed weaknesses such as class collapse or unstable forecasting behavior.")
    lines.append("")
    if forecast_summary and forecast_summary.get("ok"):
        df = forecast_summary["dataframe"]
        best_method = df.iloc[0].astype(float).idxmin()
        best_value = float(df.iloc[0].astype(float).min())
        lines.append(
            f"- The improved forecasting table suggests `{best_method}` performed best within this family, with the lowest saved error value of {best_value:.4f}."
        )
    if class_summary and class_summary.get("ok"):
        df = class_summary["dataframe"]
        best_method = df.iloc[0].astype(float).idxmax()
        best_value = float(df.iloc[0].astype(float).max())
        lines.append(
            f"- The improved classification table suggests `{best_method}` performed best within this family at {best_value:.4f}, but the absolute classification level remained modest."
        )
    lines.append("- Based on the saved numbers, improved prompt logic appears to help some forecasting variants, but it does not close the gap to strong sequence models for classification.")
    lines.append("- In other words, the prompt refinements did not fully solve class collapse or low-separation issues on the classification side.")
    lines.append("")

    lines.extend(describe_metric_summary(forecast_summary))
    lines.extend(describe_metric_summary(class_summary))
    lines.append("")
    lines.extend(describe_text_summary(get_text_summary(text_summaries, "improved_prompt_methods/logs/improved_prompt_benchmark.log")))
    lines.append("")
    lines.extend(describe_images([path for path in find_images(image_paths, "improved_prompt_methods/plots") if "documents/" not in relative_to_outputs(path).lower()]))
    lines.append("")
    return lines


def build_shap_section(csv_summaries: Dict[str, Dict[str, object]], image_paths: List[Path]) -> List[str]:
    """Summarize outputs/shap/."""
    lines = ["## 8. SHAP Interpretability"]
    metrics_summary = get_summary_by_relative_path(csv_summaries, "shap/synthetic/shap_model_metrics.csv")
    top_features_summary = get_summary_by_relative_path(csv_summaries, "shap/synthetic/shap_top_features.csv")

    lines.append("The SHAP outputs explain which timesteps are globally important for the synthetic classification model.")
    lines.append("")
    if metrics_summary and metrics_summary.get("ok"):
        metrics = metrics_summary["key_metrics"]
        lines.append(
            f"- The SHAP-analyzed model achieved accuracy={format_metric_value(metrics.get('accuracy', 'n/a'))}, "
            f"precision={format_metric_value(metrics.get('precision', 'n/a'))}, recall={format_metric_value(metrics.get('recall', 'n/a'))}, "
            f"and f1_score={format_metric_value(metrics.get('f1_score', 'n/a'))}."
        )
    if top_features_summary and top_features_summary.get("ok"):
        df = top_features_summary["dataframe"]
        top_entries = ", ".join(
            [f"{row['feature']} ({row['importance']:.4f})" for _, row in df.head(5).iterrows()]
        )
        lines.append(f"- The top saved SHAP timesteps are: {top_entries}.")
    lines.append("- The SHAP bar plot summarizes global importance, while the SHAP dot plot shows how contribution magnitude varies across samples.")
    lines.append("- Together these plots show which temporal regions the model depends on most strongly at the dataset level.")
    lines.append("")

    lines.extend(describe_metric_summary(metrics_summary))
    lines.extend(describe_metric_summary(top_features_summary))
    lines.append("")
    lines.extend(describe_images(find_images(image_paths, "shap")))
    lines.append("")
    return lines


def build_standardized_pipeline_section(csv_summaries: Dict[str, Dict[str, object]], text_summaries: Dict[str, Dict[str, object]], image_paths: List[Path]) -> List[str]:
    """Summarize outputs/standardized_synthetic_pipeline/."""
    lines = ["## 9. Standardized Synthetic Pipeline"]
    split_summary = get_summary_by_relative_path(csv_summaries, "standardized_synthetic_pipeline/tables/dataset_split_summary.csv")
    class_dist = get_summary_by_relative_path(csv_summaries, "standardized_synthetic_pipeline/tables/class_distribution.csv")

    lines.append("This pipeline standardized the synthetic dataset before Transformer training by applying chronological splits and train-only normalization.")
    lines.append("")
    if split_summary and split_summary.get("ok"):
        df = split_summary["dataframe"]
        forecasting_rows = df.loc[df["task"] == "forecasting"]
        classification_rows = df.loc[df["task"] == "classification"]
        lines.append(
            f"- Forecasting standardized splits: train={int(forecasting_rows.iloc[0]['sample_count'])}, "
            f"val={int(forecasting_rows.iloc[1]['sample_count'])}, test={int(forecasting_rows.iloc[2]['sample_count'])}."
        )
        lines.append(
            f"- Classification standardized splits: train={int(classification_rows.iloc[0]['sample_count'])}, "
            f"val={int(classification_rows.iloc[1]['sample_count'])}, test={int(classification_rows.iloc[2]['sample_count'])}."
        )
    if class_dist and class_dist.get("ok"):
        df = class_dist["dataframe"]
        lines.append("- The saved class-distribution table shows the train/validation/test class counts remain well balanced after splitting.")
    lines.append("- This preprocessing stage was needed before Transformer experiments because chronological evaluation and proper normalization reduce leakage risk.")
    lines.append("")

    lines.extend(describe_metric_summary(split_summary))
    lines.extend(describe_metric_summary(class_dist))
    lines.append("")
    lines.extend(describe_text_summary(get_text_summary(text_summaries, "standardized_synthetic_pipeline/README.md")))
    lines.extend(describe_text_summary(get_text_summary(text_summaries, "standardized_synthetic_pipeline/logs/standardize_synthetic_dataset.log")))
    lines.append("")
    lines.extend(describe_images(find_images(image_paths, "standardized_synthetic_pipeline/plots")))
    lines.append("")
    return lines


def build_transformer_section(csv_summaries: Dict[str, Dict[str, object]], text_summaries: Dict[str, Dict[str, object]], image_paths: List[Path]) -> List[str]:
    """Summarize outputs/transformer_synthetic/."""
    lines = ["## 10. Transformer Synthetic Results"]
    forecast_summary = get_summary_by_relative_path(csv_summaries, "transformer_synthetic/tables/transformer_forecasting_results.csv")
    class_summary = get_summary_by_relative_path(csv_summaries, "transformer_synthetic/tables/transformer_classification_results.csv")
    history_summary = get_summary_by_relative_path(csv_summaries, "transformer_synthetic/tables/transformer_training_history.csv")

    lines.append("The synthetic Transformer experiment validates self-attention on the standardized synthetic dataset for both forecasting and classification.")
    lines.append("")
    if forecast_summary and forecast_summary.get("ok"):
        metrics = forecast_summary["key_metrics"]
        lines.append(
            f"- Forecasting metrics were MAE={format_metric_value(metrics.get('mae', metrics.get('MAE', 'n/a')))}, "
            f"RMSE={format_metric_value(metrics.get('rmse', metrics.get('RMSE', 'n/a')))}, "
            f"MAPE={format_metric_value(metrics.get('mape', metrics.get('MAPE', 'n/a')))}."
        )
    if class_summary and class_summary.get("ok"):
        metrics = class_summary["key_metrics"]
        accuracy = metrics.get("accuracy", metrics.get("Accuracy", "n/a"))
        lines.append(f"- Classification reached accuracy={format_metric_value(accuracy)}, indicating the Transformer learned the synthetic classes extremely well.")
    lines.append("- The training curves, confusion matrix, and actual-vs-predicted plots together show that the Transformer fit the classification task more cleanly than the forecasting task.")
    lines.append("- The strong classification result is consistent with the model's ability to compare distant timesteps directly through self-attention.")
    lines.append("")

    lines.extend(describe_metric_summary(forecast_summary))
    lines.extend(describe_metric_summary(class_summary))
    lines.extend(describe_metric_summary(history_summary))
    lines.append("")
    lines.extend(describe_text_summary(get_text_summary(text_summaries, "transformer_synthetic/README.md")))
    lines.extend(describe_text_summary(get_text_summary(text_summaries, "transformer_synthetic/logs/synthetic_transformer.log")))
    lines.append("")
    lines.extend(describe_images(find_images(image_paths, "transformer_synthetic/plots")))
    lines.append("")
    return lines


def build_attention_comparison_section(csv_summaries: Dict[str, Dict[str, object]], text_summaries: Dict[str, Dict[str, object]], image_paths: List[Path]) -> List[str]:
    """Summarize outputs/attention_lstm_transformer_comparison/."""
    lines = ["## 11. LSTM vs Transformer + Attention Comparison"]
    forecast_summary = get_summary_by_relative_path(csv_summaries, "attention_lstm_transformer_comparison/tables/forecasting_lstm_vs_transformer_results.csv")
    class_summary = get_summary_by_relative_path(csv_summaries, "attention_lstm_transformer_comparison/tables/classification_lstm_vs_transformer_results.csv")
    top_attention = get_summary_by_relative_path(csv_summaries, "attention_lstm_transformer_comparison/tables/top_attention_timesteps_by_class.csv")
    classwise_attention = get_summary_by_relative_path(csv_summaries, "attention_lstm_transformer_comparison/tables/classwise_attention_importance.csv")

    lines.append("This isolated experiment compares a standalone LSTM against an attention-capable Transformer and then interprets the Transformer's attention maps.")
    lines.append("")
    if class_summary and class_summary.get("ok"):
        df = class_summary["dataframe"]
        transformer_row = df.loc[df["model"] == "Transformer"].iloc[0]
        lstm_row = df.loc[df["model"] == "LSTM"].iloc[0]
        lines.append(
            f"- On classification, the Transformer reached {transformer_row['accuracy']:.4f} accuracy and {transformer_row['f1_score']:.4f} F1, "
            f"while the LSTM reached {lstm_row['accuracy']:.4f} accuracy and {lstm_row['f1_score']:.4f} F1."
        )
    if forecast_summary and forecast_summary.get("ok"):
        df = forecast_summary["dataframe"]
        transformer_row = df.loc[df["model"] == "Transformer"].iloc[0]
        lstm_row = df.loc[df["model"] == "LSTM"].iloc[0]
        lines.append(
            f"- On forecasting, the LSTM outperformed the Transformer in this saved comparison with MAE {lstm_row['MAE']:.4f} vs {transformer_row['MAE']:.4f} "
            f"and RMSE {lstm_row['RMSE']:.4f} vs {transformer_row['RMSE']:.4f}."
        )
    if top_attention and top_attention.get("ok"):
        df = top_attention["dataframe"]
        top_rows = df.loc[df["rank"] == 1].sort_values("class_label")
        top_descriptions = ", ".join(
            [f"class {int(row['class_label'])} -> timestep {int(row['timestep'])}" for _, row in top_rows.iterrows()]
        )
        lines.append(f"- The class-specific top attended timesteps were: {top_descriptions}.")
    lines.append("- The attention heatmaps and timestep-importance plots explain why the Transformer reached 100% classification accuracy: it learned stable temporal dependencies that separate the synthetic classes cleanly.")
    lines.append("- The attention interpretation report further argues that global temporal structure, not only local spikes, contributed to the Transformer's classification advantage.")
    lines.append("- The forecasting comparison suggests recurrent dynamics can still be competitive or better for next-step numeric prediction on this dataset.")
    lines.append("")

    for relative_path in [
        "attention_lstm_transformer_comparison/tables/forecasting_lstm_vs_transformer_results.csv",
        "attention_lstm_transformer_comparison/tables/classification_lstm_vs_transformer_results.csv",
        "attention_lstm_transformer_comparison/tables/training_history_lstm_vs_transformer.csv",
        "attention_lstm_transformer_comparison/tables/forecasting_attention_timestep_importance.csv",
        "attention_lstm_transformer_comparison/tables/classification_attention_timestep_importance.csv",
        "attention_lstm_transformer_comparison/tables/classwise_attention_importance.csv",
        "attention_lstm_transformer_comparison/tables/top_attention_timesteps_by_class.csv",
    ]:
        lines.extend(describe_metric_summary(get_summary_by_relative_path(csv_summaries, relative_path)))

    lines.append("")
    lines.extend(describe_text_summary(get_text_summary(text_summaries, "attention_lstm_transformer_comparison/README.md")))
    lines.extend(describe_text_summary(get_text_summary(text_summaries, "attention_lstm_transformer_comparison/logs/attention_lstm_transformer_comparison.log")))
    lines.extend(describe_text_summary(get_text_summary(text_summaries, "attention_lstm_transformer_comparison/attention/attention_interpretation_report.md")))
    lines.append("")
    lines.extend(describe_images(find_images(image_paths, "attention_lstm_transformer_comparison/plots")))
    lines.extend(describe_images(find_images(image_paths, "attention_lstm_transformer_comparison/attention")))
    lines.append("")
    return lines


def build_key_findings_section() -> List[str]:
    """Create concise takeaways across the project."""
    return [
        "## 12. Key Findings",
        "- Transformer is the strongest classification model in the dedicated synthetic Transformer and attention-comparison runs, reaching 100% on the standardized synthetic classification split.",
        "- LSTM remains strong for forecasting and, in the direct LSTM-vs-Transformer comparison, outperformed the Transformer on the saved standardized synthetic forecasting split.",
        "- Prompt-based methods are interpretable and useful for qualitative reasoning, but they remain weaker and less stable than learned sequence models on most classification tasks.",
        "- SHAP highlights globally important timesteps and provides a model-agnostic explanation of temporal importance.",
        "- Attention visualizations show temporal dependency structure directly and help explain why the Transformer separates synthetic classes so effectively.",
        "- Real-world weather/electricity results are weaker and noisier than synthetic results, confirming that deployment-like data is more challenging.",
        "",
    ]


def build_slide_outline_section() -> List[str]:
    """Create a 10-12 slide outline for presentation use."""
    return [
        "## 13. Presentation-Ready Slide Outline",
        "1. **Title**: LLM and Deep Learning Benchmark for Time-Series Forecasting and Classification",
        "2. **Problem**: Why benchmark forecasting and classification methods across synthetic and real data?",
        "3. **Dataset Setup**: Synthetic forecasting/classification data plus real weather/electricity extension",
        "4. **Synthetic Pipeline**: Chronological splits, normalization, and standardized sequence tensors",
        "5. **Baseline Models**: LSTM, Direct Query, Prompt Design, Tokenization",
        "6. **Prompt Engineering Experiments**: Zero-shot, Few-shot, Chain-of-thought, and improved variants",
        "7. **SHAP Interpretability**: Global timestep importance and model explanation",
        "8. **Transformer Results**: Standardized synthetic forecasting/classification performance",
        "9. **Attention Interpretability**: Heatmaps, timestep importance, and classwise focus",
        "10. **Real Dataset Extension**: Weather/electricity forecasting and classification challenges",
        "11. **Results Comparison**: When LSTM wins, when Transformer wins, and where prompt methods lag",
        "12. **Conclusion / Future Work**: Real LLM APIs, richer hybrid architectures, and stronger real-world evaluation",
        "",
    ]


def build_resume_section() -> List[str]:
    """Create concise resume / GitHub bullets."""
    return [
        "## 14. Resume / GitHub Summary",
        "- Built a modular time-series benchmark covering LSTM baselines, prompt-based methods, tokenization, Transformers, SHAP interpretability, and attention analysis across synthetic and real datasets.",
        "- Designed a standardized synthetic data pipeline with chronological splits and normalization, then trained Transformer models that achieved perfect classification accuracy on the synthetic benchmark.",
        "- Created end-to-end experiment reporting and visualization workflows for forecasting, classification, attention interpretability, and presentation-ready project summaries.",
        "",
    ]


def build_appendix_section(csv_summaries: Dict[str, Dict[str, object]], text_summaries: Dict[str, Dict[str, object]], image_paths: List[Path]) -> List[str]:
    """Add a detailed artifact appendix so every scanned relevant file is represented."""
    lines = ["## Appendix: Detailed Artifact Inventory", ""]
    lines.append("### CSV Files")
    for relative_path in sorted(csv_summaries.keys()):
        lines.extend(describe_metric_summary(csv_summaries[relative_path]))
    lines.append("")
    lines.append("### Text, Log, and Markdown Files")
    for relative_path in sorted(text_summaries.keys()):
        lines.extend(describe_text_summary(text_summaries[relative_path]))
    lines.append("")
    lines.append("### Image Files")
    lines.extend(describe_images(image_paths))
    lines.append("")
    return lines


def build_presentation_notes() -> str:
    """Create concise presentation notes for slide-by-slide talking points."""
    lines = [
        "# Presentation Notes",
        "",
        "## Slide 1: Title",
        "- Introduce the project as a benchmark for time-series forecasting and classification.",
        "- Emphasize the mix of classical neural baselines, prompt-style methods, and Transformer interpretability.",
        "",
        "## Slide 2: Problem",
        "- Explain why time-series tasks need both prediction quality and interpretability.",
        "- Motivate comparing heuristic prompt methods with learned sequence models.",
        "",
        "## Slide 3: Dataset",
        "- Use `synthetic_data_visualization/plots/class_distribution.png` and `synthetic_data_visualization/plots/class_mean_patterns.png`.",
        "- Explain that the synthetic classification data contains distinctive waveform classes and the forecasting data uses rolling windows.",
        "",
        "## Slide 4: Synthetic Pipeline",
        "- Use `standardized_synthetic_pipeline/plots/classification_distribution_train_val_test.png` and `standardized_synthetic_pipeline/plots/forecasting_target_distribution_train_val_test.png`.",
        "- Highlight chronological train/validation/test splitting and train-only normalization.",
        "",
        "## Slide 5: Baseline Models",
        "- Use `plots/forecasting_comparison.png`, `plots/classification_lstm.png`, and `plots/classification_tokenization.png` if helpful.",
        "- Explain the baseline mix: LSTM, direct_query, prompt_design, tokenization.",
        "",
        "## Slide 6: Prompt Engineering",
        "- Use `prompt_experiments_synthetic/plots/prompt_forecasting_mae_comparison.png` and `prompt_experiments_synthetic/plots/prompt_classification_accuracy_comparison.png`.",
        "- State that prompt-only methods are interpretable but inconsistent, especially for classification.",
        "",
        "## Slide 7: Improved Prompt Methods",
        "- Use `improved_prompt_methods/plots/improved_forecasting_mae_comparison.png` and `improved_prompt_methods/plots/improved_classification_accuracy_comparison.png`.",
        "- Explain that forecasting improved somewhat but classification remained weak.",
        "",
        "## Slide 8: SHAP",
        "- Use `shap/synthetic/shap_summary_bar.png` and `shap/synthetic/shap_summary_dot.png`.",
        "- Explain that SHAP identifies the most influential timesteps globally.",
        "",
        "## Slide 9: Transformer",
        "- Use `transformer_synthetic/plots/transformer_classification_confusion_matrix.png` and `transformer_synthetic/plots/transformer_forecasting_actual_vs_predicted.png`.",
        "- Highlight perfect synthetic classification and solid but not dominant forecasting performance.",
        "",
        "## Slide 10: Attention",
        "- Use `attention_lstm_transformer_comparison/attention/classification_average_attention_heatmap.png`, `attention_lstm_transformer_comparison/attention/classwise_attention_importance.png`, and `attention_lstm_transformer_comparison/plots/classification_accuracy_comparison.png`.",
        "- Explain that attention reveals class-specific temporal focus and helps justify the Transformer's 100% classification accuracy.",
        "",
        "## Slide 11: Real Dataset Extension",
        "- Use `real_weather/plots/real_forecasting_prompt_design_actual_vs_predicted.png`, `real_weather/plots/real_classification_lstm_confusion_matrix.png`, and `real_weather/plots/real_forecasting_lstm_error_distribution.png`.",
        "- Emphasize that real-world data is noisier and harder, lowering performance across methods.",
        "",
        "## Slide 12: Results and Conclusion",
        "- Key result: Transformer is best for synthetic classification; LSTM remains strong for forecasting.",
        "- Key result: prompt methods are useful for interpretability but weaker than learned sequence models.",
        "- Future work: stronger real-data experiments, real LLM APIs, and hybrid architectures.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """Scan outputs/ and generate the two Markdown reports."""
    if not OUTPUTS_DIR.exists():
        print_status(f"outputs/ directory not found at {OUTPUTS_DIR}")
        return

    print_status(f"Scanning outputs directory: {OUTPUTS_DIR}")
    scan = scan_outputs_tree(OUTPUTS_DIR)

    csv_summaries: Dict[str, Dict[str, object]] = {}
    text_summaries: Dict[str, Dict[str, object]] = {}
    skipped_files: List[str] = []

    for path in scan["csv_files"]:  # type: ignore[index]
        summary = safe_read_csv(path)
        csv_summaries[relative_to_outputs(path)] = summary
        if not summary.get("ok"):
            skipped_files.append(f"CSV skipped: {relative_to_outputs(path)} -> {summary.get('error', 'unknown error')}")

    for path in scan["text_files"]:  # type: ignore[index]
        summary = safe_read_text(path)
        text_summaries[relative_to_outputs(path)] = summary
        if not summary.get("ok"):
            skipped_files.append(f"Text skipped: {relative_to_outputs(path)} -> {summary.get('error', 'unknown error')}")

    image_paths: List[Path] = scan["image_files"]  # type: ignore[assignment]

    report_lines: List[str] = []
    report_lines.extend(build_project_overview())
    report_lines.extend(build_folder_map_section(scan))
    report_lines.extend(build_synthetic_visualization_section(csv_summaries, text_summaries, image_paths))
    report_lines.extend(build_baseline_benchmark_section(csv_summaries, image_paths))
    report_lines.extend(build_real_weather_section(csv_summaries, text_summaries, image_paths))
    report_lines.extend(build_prompt_experiments_section(csv_summaries, text_summaries, image_paths))
    report_lines.extend(build_improved_prompt_section(csv_summaries, text_summaries, image_paths))
    report_lines.extend(build_shap_section(csv_summaries, image_paths))
    report_lines.extend(build_standardized_pipeline_section(csv_summaries, text_summaries, image_paths))
    report_lines.extend(build_transformer_section(csv_summaries, text_summaries, image_paths))
    report_lines.extend(build_attention_comparison_section(csv_summaries, text_summaries, image_paths))
    report_lines.extend(build_key_findings_section())
    report_lines.extend(build_slide_outline_section())
    report_lines.extend(build_resume_section())
    report_lines.extend(build_appendix_section(csv_summaries, text_summaries, image_paths))

    if skipped_files:
        report_lines.append("## Skipped Files")
        for item in skipped_files:
            report_lines.append(f"- {item}")
        report_lines.append("")

    SUMMARY_REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")
    PRESENTATION_NOTES_PATH.write_text(build_presentation_notes(), encoding="utf-8")

    print_status(f"Folders scanned: {len(scan['all_directories'])}")
    print_status(f"CSV files read: {len(scan['csv_files'])}")
    print_status(f"Images indexed: {len(scan['image_files'])}")
    if skipped_files:
        print_status(f"Skipped files logged: {len(skipped_files)}")
    print_status(f"Summary report saved: {SUMMARY_REPORT_PATH}")
    print_status(f"Presentation notes saved: {PRESENTATION_NOTES_PATH}")


if __name__ == "__main__":
    main()
