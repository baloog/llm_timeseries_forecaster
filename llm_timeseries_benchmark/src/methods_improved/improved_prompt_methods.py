"""
Improved Prompt-Based Methods for Time Series Analysis.

This module implements enhanced versions of prompt engineering approaches
for time series forecasting and classification. These methods incorporate
better statistical reasoning while maintaining interpretability.

The improvements focus on:
- Better trend estimation for forecasting
- Preventing class collapse in classification
- Incorporating volatility and variance analysis
- Using weighted approaches for temporal importance
"""

import numpy as np
from typing import Tuple, List, Dict, Any
import logging


class ImprovedPromptMethods:
    """
    Collection of improved prompt-based methods for time series analysis.

    These methods simulate advanced prompt engineering strategies that
    incorporate statistical reasoning and domain knowledge.
    """

    @staticmethod
    def improved_zero_shot_forecast(series: np.ndarray) -> float:
        """
        Improved zero-shot forecasting using trend extrapolation.

        This method predicts the next value by extrapolating the recent trend.
        It uses the difference between the last two values as the trend.

        Args:
            series: Input time series array of shape (sequence_length,)

        Returns:
            float: Predicted next value

        Example:
            >>> series = np.array([1.0, 1.1, 1.3, 1.2, 1.4])
            >>> prediction = ImprovedPromptMethods.improved_zero_shot_forecast(series)
        """
        if len(series) < 2:
            return series[-1] if len(series) > 0 else 0.0

        # Compute trend as difference between last two values
        trend = series[-1] - series[-2]

        # Extrapolate: next value = last value + trend
        prediction = series[-1] + trend

        return float(prediction)

    @staticmethod
    def improved_few_shot_forecast(series: np.ndarray) -> float:
        """
        Improved few-shot forecasting using weighted recent values.

        This method computes a weighted average of the last 5 values,
        giving more importance to recent observations.

        Args:
            series: Input time series array of shape (sequence_length,)

        Returns:
            float: Predicted next value

        Example:
            >>> series = np.array([1.0, 1.1, 1.3, 1.2, 1.4, 1.5, 1.3])
            >>> prediction = ImprovedPromptMethods.improved_few_shot_forecast(series)
        """
        if len(series) < 5:
            # Fallback to simple average if not enough data
            return float(np.mean(series))

        # Use last 5 values with increasing weights
        recent_values = series[-5:]
        weights = np.array([1, 2, 3, 4, 5])  # More weight to recent values

        # Compute weighted average
        prediction = np.sum(recent_values * weights) / np.sum(weights)

        return float(prediction)

    @staticmethod
    def improved_chain_of_thought_forecast(series: np.ndarray) -> float:
        """
        Improved chain-of-thought forecasting with volatility adjustment.

        This method follows a step-by-step reasoning process:
        1. Compute trend from recent differences
        2. Assess volatility of recent values
        3. Adjust trend impact based on volatility

        Args:
            series: Input time series array of shape (sequence_length,)

        Returns:
            float: Predicted next value

        Example:
            >>> series = np.array([1.0, 1.1, 1.3, 1.2, 1.4, 1.5, 1.3, 1.6])
            >>> prediction = ImprovedPromptMethods.improved_chain_of_thought_forecast(series)
        """
        if len(series) < 5:
            return float(series[-1]) if len(series) > 0 else 0.0

        # Step 1: Compute trend from last 3 differences
        if len(series) >= 4:
            recent_diffs = np.diff(series[-4:])  # Last 3 differences
            trend = np.mean(recent_diffs)
        else:
            trend = series[-1] - series[-2] if len(series) >= 2 else 0.0

        # Step 2: Compute volatility as std of last 5 values
        recent_values = series[-5:]
        volatility = np.std(recent_values)

        # Step 3: Adjust prediction based on volatility
        base_prediction = series[-1] + trend

        # If volatility is high, reduce trend impact
        volatility_threshold = 0.2  # Adjust based on data scale
        if volatility > volatility_threshold:
            prediction = series[-1] + 0.5 * trend
        else:
            prediction = base_prediction

        return float(prediction)

    @staticmethod
    def improved_zero_shot_classification(series: np.ndarray) -> int:
        """
        Improved zero-shot classification using overall trend analysis.

        Classifies based on overall trend from first to last value:
        - Class 0: Strong decreasing trend
        - Class 1: Stable trend
        - Class 2: Strong increasing trend

        Args:
            series: Input time series array of shape (sequence_length,)

        Returns:
            int: Predicted class (0, 1, or 2)

        Example:
            >>> series = np.array([2.0, 1.8, 1.6, 1.4, 1.2])  # Decreasing
            >>> prediction = ImprovedPromptMethods.improved_zero_shot_classification(series)
            >>> # Returns 0
        """
        if len(series) < 2:
            return 1  # Default to stable

        # Compute overall trend
        trend = series[-1] - series[0]

        # Classify based on trend magnitude
        if trend > 0.5:
            return 2  # Increasing
        elif trend < -0.5:
            return 0  # Decreasing
        else:
            return 1  # Stable

    @staticmethod
    def improved_few_shot_classification(series: np.ndarray) -> int:
        """
        Improved few-shot classification using half-comparison with tighter thresholds.

        Compares the mean of the first half vs second half of the series
        using tighter thresholds to prevent class collapse.

        Args:
            series: Input time series array of shape (sequence_length,)

        Returns:
            int: Predicted class (0, 1, or 2)

        Example:
            >>> series = np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5])  # Increasing
            >>> prediction = ImprovedPromptMethods.improved_few_shot_classification(series)
            >>> # Returns 2
        """
        if len(series) < 4:
            return 1  # Default to stable

        # Split into first and second half
        mid_point = len(series) // 2
        first_half = series[:mid_point]
        second_half = series[mid_point:]

        # Compute means
        first_mean = np.mean(first_half)
        second_mean = np.mean(second_half)

        # Compare with tighter threshold
        difference = second_mean - first_mean

        if difference > 0.3:
            return 2  # Increasing
        elif difference < -0.3:
            return 0  # Decreasing
        else:
            return 1  # Stable

    @staticmethod
    def improved_chain_of_thought_classification(series: np.ndarray) -> int:
        """
        Improved chain-of-thought classification using slope and variance analysis.

        This method follows a step-by-step reasoning process:
        1. Compute slope using linear regression
        2. Compute variance of the series
        3. Make decision based on slope and variance

        Designed to prevent class collapse by using multiple criteria.

        Args:
            series: Input time series array of shape (sequence_length,)

        Returns:
            int: Predicted class (0, 1, or 2)

        Example:
            >>> series = np.array([1.0, 1.2, 1.1, 1.3, 1.2, 1.4])  # Slightly increasing with variation
            >>> prediction = ImprovedPromptMethods.improved_chain_of_thought_classification(series)
        """
        if len(series) < 3:
            return 1  # Default to stable

        # Step 1: Compute slope using linear regression
        try:
            t = np.arange(len(series))
            slope = np.polyfit(t, series, 1)[0]
        except np.RankWarning:
            # Fallback if polyfit fails
            slope = (series[-1] - series[0]) / (len(series) - 1)

        # Step 2: Compute variance
        variance = np.var(series)

        # Step 3: Decision logic with multiple criteria
        slope_threshold = 0.3
        variance_threshold = 0.1  # Adjust based on data scale

        if slope > slope_threshold:
            return 2  # Strong increasing trend
        elif slope < -slope_threshold:
            return 0  # Strong decreasing trend
        else:
            # In the stable slope range, use variance to decide
            if variance < variance_threshold:
                return 1  # Truly stable (low variance)
            else:
                # High variance in stable slope region
                # Use slope sign as tiebreaker
                if slope > 0:
                    return 2  # Slight upward tendency
                elif slope < 0:
                    return 0  # Slight downward tendency
                else:
                    return 1  # Exactly stable

    @staticmethod
    def run_forecasting_methods(series: np.ndarray) -> Dict[str, float]:
        """
        Run all improved forecasting methods on a single series.

        Args:
            series: Input time series array

        Returns:
            Dict with method names as keys and predictions as values
        """
        return {
            'improved_zero_shot': ImprovedPromptMethods.improved_zero_shot_forecast(series),
            'improved_few_shot': ImprovedPromptMethods.improved_few_shot_forecast(series),
            'improved_chain_of_thought': ImprovedPromptMethods.improved_chain_of_thought_forecast(series)
        }

    @staticmethod
    def run_classification_methods(series: np.ndarray) -> Dict[str, int]:
        """
        Run all improved classification methods on a single series.

        Args:
            series: Input time series array

        Returns:
            Dict with method names as keys and predictions as values
        """
        return {
            'improved_zero_shot': ImprovedPromptMethods.improved_zero_shot_classification(series),
            'improved_few_shot': ImprovedPromptMethods.improved_few_shot_classification(series),
            'improved_chain_of_thought': ImprovedPromptMethods.improved_chain_of_thought_classification(series)
        }


def validate_methods():
    """
    Validation function to test methods with known patterns.

    This function tests the methods on synthetic data with known
    characteristics to ensure they work as expected.
    """
    logger = logging.getLogger(__name__)

    # Test forecasting methods
    logger.info("Testing forecasting methods...")

    # Increasing series
    increasing_series = np.array([1.0, 1.2, 1.4, 1.6, 1.8])
    pred_inc = ImprovedPromptMethods.run_forecasting_methods(increasing_series)
    logger.info(f"Increasing series predictions: {pred_inc}")

    # Decreasing series
    decreasing_series = np.array([2.0, 1.8, 1.6, 1.4, 1.2])
    pred_dec = ImprovedPromptMethods.run_forecasting_methods(decreasing_series)
    logger.info(f"Decreasing series predictions: {pred_dec}")

    # Stable series
    stable_series = np.array([1.5, 1.4, 1.6, 1.5, 1.4])
    pred_stable = ImprovedPromptMethods.run_forecasting_methods(stable_series)
    logger.info(f"Stable series predictions: {pred_stable}")

    # Test classification methods
    logger.info("Testing classification methods...")

    class_pred_inc = ImprovedPromptMethods.run_classification_methods(increasing_series)
    logger.info(f"Increasing series classification: {class_pred_inc}")

    class_pred_dec = ImprovedPromptMethods.run_classification_methods(decreasing_series)
    logger.info(f"Decreasing series classification: {class_pred_dec}")

    class_pred_stable = ImprovedPromptMethods.run_classification_methods(stable_series)
    logger.info(f"Stable series classification: {class_pred_stable}")

    logger.info("Method validation completed")


if __name__ == "__main__":
    # Set up logging for testing
    logging.basicConfig(level=logging.INFO)

    # Run validation
    validate_methods()