"""
real_weather_electricity.py

Purpose:
Cleans the real Kaggle electricity + weather dataset and converts it into the
same project-ready format used by llm_time_git.

Raw input:
data/raw/electricity_consumption_based_weather_dataset.csv

Generated outputs:
data/processed/real_forecasting_data.npy
data/processed/real_forecasting_targets.npy
data/processed/real_classification_data.npy
data/processed/real_classification_labels.npy
data/processed/real_cleaned_weather_electricity.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


# -----------------------------
# Paths
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "electricity_consumption_based_weather_dataset.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------
# Settings
# -----------------------------
WINDOW_SIZE = 50

FEATURE_COLUMNS = [
    "AWND",
    "PRCP",
    "TMAX",
    "TMIN",
    "daily_consumption",
]

TARGET_COLUMN = "daily_consumption"


def load_and_clean_data() -> pd.DataFrame:
    """
    Loads the raw CSV, cleans missing values, fixes dates,
    sorts chronologically, and keeps only useful columns.
    """

    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Raw file not found: {RAW_FILE}")

    df = pd.read_csv(RAW_FILE)

    # Clean column names
    df.columns = df.columns.str.strip()

    required_columns = ["date"] + FEATURE_COLUMNS
    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    # Convert date column
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Remove rows with invalid dates
    df = df.dropna(subset=["date"])

    # Sort by date
    df = df.sort_values("date").reset_index(drop=True)

    # Convert numeric columns
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill missing numeric values
    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].interpolate(method="linear")
    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].ffill().bfill()

    # Remove duplicate dates
    df = df.drop_duplicates(subset=["date"], keep="first")

    # Save cleaned CSV for checking
    cleaned_csv_path = PROCESSED_DIR / "real_cleaned_weather_electricity.csv"
    df.to_csv(cleaned_csv_path, index=False)

    return df


def create_forecasting_dataset(df: pd.DataFrame):
    """
    Creates forecasting data.

    Input:
    past 50 days of weather + electricity features

    Target:
    next day's electricity consumption
    """

    scaler = MinMaxScaler()

    scaled_features = scaler.fit_transform(df[FEATURE_COLUMNS])

    X = []
    y = []

    target_index = FEATURE_COLUMNS.index(TARGET_COLUMN)

    for i in range(len(scaled_features) - WINDOW_SIZE):
        X.append(scaled_features[i : i + WINDOW_SIZE])
        y.append(scaled_features[i + WINDOW_SIZE, target_index])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    return X, y


def create_classification_labels(consumption_values: np.ndarray) -> np.ndarray:
    """
    Converts electricity consumption into 3 classes.

    Class 0 = Low consumption
    Class 1 = Medium consumption
    Class 2 = High consumption

    Labels are created using 33rd and 66th percentiles.
    """

    low_threshold = np.percentile(consumption_values, 33)
    high_threshold = np.percentile(consumption_values, 66)

    labels = []

    for value in consumption_values:
        if value <= low_threshold:
            labels.append(0)
        elif value <= high_threshold:
            labels.append(1)
        else:
            labels.append(2)

    return np.array(labels, dtype=np.int64)


def create_classification_dataset(df: pd.DataFrame):
    """
    Creates classification data.

    Input:
    past 50 days of weather + electricity features

    Target:
    classify next day's electricity usage as:
    0 = low
    1 = medium
    2 = high
    """

    scaler = MinMaxScaler()

    scaled_features = scaler.fit_transform(df[FEATURE_COLUMNS])
    raw_consumption = df[TARGET_COLUMN].values

    labels = create_classification_labels(raw_consumption)

    X = []
    y = []

    for i in range(len(scaled_features) - WINDOW_SIZE):
        X.append(scaled_features[i : i + WINDOW_SIZE])
        y.append(labels[i + WINDOW_SIZE])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    return X, y


def main():
    print("Loading and cleaning real electricity + weather dataset...")

    df = load_and_clean_data()

    print(f"Cleaned dataset shape: {df.shape}")

    X_forecast, y_forecast = create_forecasting_dataset(df)
    X_class, y_class = create_classification_dataset(df)

    np.save(PROCESSED_DIR / "real_forecasting_data.npy", X_forecast)
    np.save(PROCESSED_DIR / "real_forecasting_targets.npy", y_forecast)
    np.save(PROCESSED_DIR / "real_classification_data.npy", X_class)
    np.save(PROCESSED_DIR / "real_classification_labels.npy", y_class)

    print("Real dataset preprocessing completed.")
    print(f"Forecasting data shape: {X_forecast.shape}")
    print(f"Forecasting target shape: {y_forecast.shape}")
    print(f"Classification data shape: {X_class.shape}")
    print(f"Classification labels shape: {y_class.shape}")

    unique, counts = np.unique(y_class, return_counts=True)
    print("Classification label distribution:")
    for label, count in zip(unique, counts):
        print(f"Class {label}: {count}")


if __name__ == "__main__":
    main()