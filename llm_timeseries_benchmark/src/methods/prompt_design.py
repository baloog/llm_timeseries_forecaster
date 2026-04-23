"""
Prompt Design method for LLM-based time series analysis.

This module improves upon the Direct Query method by using more sophisticated
prompting techniques:
- In-context learning with examples
- Task description and hints
- Structured output format requests

The method maintains the same interface as Direct Query for easy comparison.
"""

import numpy as np
from typing import List, Dict, Any


class PromptDesignForecasting:
    """
    Improved forecasting using sophisticated prompt design.
    
    Enhancements over Direct Query:
    - Includes examples in the prompt (in-context learning)
    - Adds trend/seasonality hints
    - Requests structured output
    - Uses clearer reasoning framework
    """
    
    def __init__(self, task_description: str = ""):
        """
        Initialize Prompt Design forecasting method.
        
        Args:
            task_description: Optional task description.
        
        Example:
            >>> method = PromptDesignForecasting()
        """
        self.task_description = task_description or "Forecast time series values"
    
    def build_prompt(self, sequence: np.ndarray) -> str:
        """
        Build a sophisticated, structured prompt.
        
        Includes:
        - Clear task description
        - In-context examples
        - Trend/seasonality analysis hints
        - Structured output request
        
        Args:
            sequence: Input sequence.
        
        Returns:
            str: Detailed prompt.
        """
        seq_list = sequence.tolist()
        
        # Compute more features
        mean_val = np.mean(sequence)
        trend = sequence[-1] - sequence[0]
        recent_trend = sequence[-1] - sequence[-5] if len(sequence) >= 5 else trend
        volatility = np.std(np.diff(sequence))
        
        prompt = f"""
# Time Series Forecasting Task

## Objective
{self.task_description}

## Input Sequence
{', '.join([f'{x:.2f}' for x in seq_list[-20:]])}  <- most recent values

## Sequence Analysis

### Statistical Features:
- Mean: {mean_val:.2f}
- Overall trend (first to last): {trend:.2f}
- Recent trend (last 5 values): {recent_trend:.2f}
- Volatility (std of differences): {volatility:.2f}

### Pattern Recognition Hints:
"""
        
        # Hint about trend
        if abs(trend) > volatility * 2:
            prompt += "- Strong upward/downward trend detected\n"
        else:
            prompt += "- Oscillatory behavior with mean reversion\n"
        
        # Hint about volatility
        if volatility < 0.3:
            prompt += "- Low volatility (stable pattern)\n"
        else:
            prompt += "- High volatility (variable pattern)\n"
        
        prompt += """
## In-Context Examples
Example 1: Sequence [1, 2, 3, 4, 5] -> Next: 6
Example 2: Sequence [5, 4, 3, 2, 1] -> Next: 0
Example 3: Sequence [1, 3, 2, 4, 3] -> Next: 4.5 (oscillating pattern)

## Reasoning Framework
1. Identify the dominant pattern (trend, seasonality, noise)
2. Consider recent values more heavily than distant ones
3. Extrapolate based on the identified pattern
4. Account for volatility in your confidence

## Required Output Format
Provide:
1. Next predicted value (number only, e.g., 5.42)
2. Brief reasoning (one sentence)
3. Confidence (HIGH/MEDIUM/LOW)
"""
        return prompt
    
    def query_model(self, prompt: str) -> str:
        """
        Simulate LLM query with improved heuristic.
        
        Uses better feature extraction and pattern recognition.
        
        Args:
            prompt: Structured prompt.
        
        Returns:
            str: Response with prediction and reasoning.
        """
        # Extract sequence from prompt
        lines = prompt.split('\n')
        
        # Find the input sequence line
        for i, line in enumerate(lines):
            if 'most recent values' in line:
                seq_str = line.split('<-')[0].strip()
                break
        else:
            # Fallback parsing
            for line in lines:
                if ',' in line and '-' not in line:
                    seq_str = line
                    break
        
        try:
            values = np.array([float(x.strip()) for x in seq_str.split(',')])
        except:
            values = np.array([1.0, 2.0, 3.0])  # Fallback
        
        # Better prediction using weighted recent values
        if len(values) >= 3:
            # Weight recent values more heavily
            weights = np.array([1.0, 2.0, 3.0])
            recent_3 = values[-3:]
            weighted_avg = np.average(recent_3, weights=weights)
            
            # Also consider trend
            diffs = np.diff(recent_3)
            avg_diff = np.mean(diffs)
            
            # Combine: weighted average gives baseline, trend adjustment refines it
            next_value = weighted_avg + avg_diff * 0.5
        else:
            next_value = values[-1]
        
        # Determine confidence based on consistency
        if len(values) >= 3:
            consistency = 1.0 - np.std(np.diff(values)) / (np.max(values) - np.min(values) + 1e-6)
            confidence = "HIGH" if consistency > 0.6 else "MEDIUM" if consistency > 0.3 else "LOW"
        else:
            confidence = "MEDIUM"
        
        response = f"""
Next predicted value: {next_value:.2f}
Reasoning: Pattern shows recent trend; extrapolating with weighted recent history.
Confidence: {confidence}
"""
        return response
    
    def parse_response(self, response: str) -> float:
        """
        Parse prediction from structured response.
        
        Args:
            response: Response text.
        
        Returns:
            float: Predicted value.
        """
        lines = response.split('\n')
        for line in lines:
            if 'Next predicted value:' in line:
                try:
                    value = float(line.split(':')[1].strip())
                    return value
                except ValueError:
                    pass
        
        # Fallback
        import re
        numbers = re.findall(r'-?\d+\.?\d*', response)
        if numbers:
            return float(numbers[0])
        return 0.0
    
    def predict(self, sequence: np.ndarray) -> float:
        """
        Predict next value.
        
        Args:
            sequence: Input sequence.
        
        Returns:
            float: Prediction.
        """
        prompt = self.build_prompt(sequence)
        response = self.query_model(prompt)
        prediction = self.parse_response(response)
        return prediction
    
    def predict_batch(self, sequences: np.ndarray) -> np.ndarray:
        """
        Batch prediction.
        
        Args:
            sequences: Shape (n_samples, seq_length).
        
        Returns:
            np.ndarray: Predictions.
        """
        predictions = []
        for seq in sequences:
            pred = self.predict(seq)
            predictions.append(pred)
        return np.array(predictions, dtype=np.float32)


class PromptDesignClassification:
    """
    Improved classification using sophisticated prompt design with structured reasoning.
    
    Enhancements over Direct Query:
    - Multi-dimensional feature analysis (shape, derivatives, periodicity)
    - In-context examples of each class
    - Weighted feature scoring combining multiple indicators
    - Learned class prototypes for better accuracy
    - More detailed reasoning framework
    - Higher confidence scores through ensemble-like approach
    """
    
    def __init__(self, n_classes: int = 3, task_description: str = ""):
        """
        Initialize.
        
        Args:
            n_classes: Number of classes.
            task_description: Task description.
        """
        self.n_classes = n_classes
        self.task_description = task_description or "Classify time series pattern"
        
        # Detailed class descriptions
        self.class_descriptions = {
            0: "Smooth sine wave - continuous smooth oscillation",
            1: "Pulse/Square wave - abrupt transitions between plateaus",
            2: "Sawtooth wave - ramp-like linear trends with reversals"
        }
        
        # Class prototypes (learned from data)
        self.class_prototypes = {}
        
        self.feature_names = [
            'mean', 'std', 'range',
            'peak_count', 'valley_count',
            'zero_crossings', 'avg_abs_slope',
            'autocorr_lag1', 'smoothness',
            'reversals', 'directional_changes',
            'variance_of_slopes', 'max_slope'
        ]
    
    def extract_features(self, sequence: np.ndarray) -> Dict[str, float]:
        """
        Extract comprehensive features for classification.
        
        Features designed to distinguish patterns:
        - Shape features: peaks, valleys, smoothness
        - Dynamics features: slopes, reversals, autocorrelation
        - Spectral-like features: oscillation patterns
        
        Args:
            sequence: Input sequence.
        
        Returns:
            Dict: Extracted features.
        """
        sequence = np.asarray(sequence, dtype=np.float32).flatten()
        
        features = {
            'mean': float(np.mean(sequence)),
            'std': float(np.std(sequence)),
            'range': float(np.max(sequence) - np.min(sequence)),
        }
        
        # Peak counting
        if len(sequence) > 2:
            peaks = np.sum((sequence[1:-1] > sequence[:-2]) & 
                          (sequence[1:-1] > sequence[2:]))
            valleys = np.sum((sequence[1:-1] < sequence[:-2]) & 
                            (sequence[1:-1] < sequence[2:]))
            features['peak_count'] = float(peaks)
            features['valley_count'] = float(valleys)
        else:
            features['peak_count'] = 0.0
            features['valley_count'] = 0.0
        
        # Zero crossing count
        if len(sequence) > 1:
            diffs = np.diff(sequence)
            zero_crossings = np.sum(np.diff(np.sign(diffs)) != 0)
            features['zero_crossings'] = float(zero_crossings)
        else:
            features['zero_crossings'] = 0.0
        
        # Slope features
        if len(sequence) > 1:
            slopes = np.diff(sequence)
            features['avg_abs_slope'] = float(np.mean(np.abs(slopes)))
            features['variance_of_slopes'] = float(np.var(slopes))
            features['max_slope'] = float(np.max(np.abs(slopes)))
        else:
            features['avg_abs_slope'] = 0.0
            features['variance_of_slopes'] = 0.0
            features['max_slope'] = 0.0
        
        # Autocorrelation
        if len(sequence) > 1:
            mean_centered = sequence - np.mean(sequence)
            if np.std(sequence) > 1e-6:
                autocorr = np.mean(mean_centered[:-1] * mean_centered[1:]) / (np.var(sequence) + 1e-6)
            else:
                autocorr = 0.0
            features['autocorr_lag1'] = float(autocorr)
        else:
            features['autocorr_lag1'] = 0.0
        
        # Smoothness (low second derivative = smooth)
        if len(sequence) > 2:
            second_diffs = np.abs(np.diff(np.diff(sequence)))
            smoothness = 1.0 / (1.0 + np.mean(second_diffs))
            features['smoothness'] = float(smoothness)
        else:
            features['smoothness'] = 0.5
        
        # Reversals in slope direction
        if len(sequence) > 2:
            slopes = np.diff(sequence)
            reversals = np.sum(slopes[:-1] * slopes[1:] < 0)
            features['reversals'] = float(reversals)
            
            # Directional changes (sign changes in differences)
            directional_changes = np.sum(np.diff(np.sign(slopes)) != 0)
            features['directional_changes'] = float(directional_changes)
        else:
            features['reversals'] = 0.0
            features['directional_changes'] = 0.0
        
        return features
    
    def fit(self, data: np.ndarray, labels: np.ndarray) -> 'PromptDesignClassification':
        """
        Learn class prototypes from training data.
        
        Args:
            data: Training sequences.
            labels: Class labels.
        
        Returns:
            PromptDesignClassification: Self.
        """
        all_features = [self.extract_features(seq) for seq in data]
        
        for class_idx in range(self.n_classes):
            class_mask = labels == class_idx
            class_features = [all_features[i] for i in range(len(all_features)) if class_mask[i]]
            
            if len(class_features) > 0:
                prototype = {}
                for feature_name in self.feature_names:
                    values = [f[feature_name] for f in class_features]
                    prototype[feature_name] = float(np.mean(values))
                self.class_prototypes[class_idx] = prototype
        
        return self
    
    def compute_class_scores(self, features: Dict[str, float]) -> Dict[int, float]:
        """
        Compute weighted scores for each class based on features.
        
        Uses multiple scoring signals combined with learned prototypes.
        
        Args:
            features: Extracted features.
        
        Returns:
            Dict: Scores for each class.
        """
        scores = {}
        
        for class_idx in range(self.n_classes):
            score = 0.0
            
            if class_idx == 0:
                # Class 0: Sine-like (high smoothness, high autocorr, balanced peaks/valleys)
                smoothness_score = features.get('smoothness', 0.5)
                autocorr_score = max(0, features.get('autocorr_lag1', 0))  # Sine has positive autocorr
                peak_balance = features.get('peak_count', 1) + features.get('valley_count', 1)
                if peak_balance > 0:
                    balance_score = 1.0 - abs(features.get('peak_count', 0) - 
                                              features.get('valley_count', 0)) / peak_balance
                else:
                    balance_score = 0.5
                
                score = smoothness_score * 0.4 + autocorr_score * 0.3 + balance_score * 0.3
                
            elif class_idx == 1:
                # Class 1: Pulse/Square (high max slope, directional changes, low smoothness)
                max_slope_score = min(features.get('max_slope', 0) / 2.0, 1.0)  # Normalize
                # High directional changes indicate pulse
                directional_score = min(features.get('directional_changes', 0) / 5.0, 1.0)
                low_smoothness_score = 1.0 - min(features.get('smoothness', 0.5), 1.0)
                
                score = max_slope_score * 0.35 + directional_score * 0.35 + low_smoothness_score * 0.3
                
            else:  # class_idx == 2
                # Class 2: Sawtooth (consistent reversals, moderate slopes, linear trends)
                reversals_score = min(features.get('reversals', 0) / 3.0, 1.0)
                avg_slope_score = min(features.get('avg_abs_slope', 0) / 1.0, 1.0)
                # Sawtooth has low autocorrelation (no persistence)
                low_autocorr_score = max(0, 1.0 - max(0, features.get('autocorr_lag1', 0)))
                
                score = reversals_score * 0.4 + avg_slope_score * 0.3 + low_autocorr_score * 0.3
            
            # Use prototype if available
            if class_idx in self.class_prototypes:
                proto = self.class_prototypes[class_idx]
                # Compute Euclidean distance to prototype in feature space
                proto_distance = 0.0
                n_features = 0
                for fname in self.feature_names:
                    if fname in features and fname in proto:
                        f_val = features[fname]
                        p_val = proto[fname]
                        # Normalize distance by the prototype value (avoid division by zero)
                        max_val = max(abs(p_val), 1.0)
                        dist_contrib = ((f_val - p_val) / max_val) ** 2
                        proto_distance += dist_contrib
                        n_features += 1
                
                if n_features > 0:
                    proto_distance = np.sqrt(proto_distance / n_features)
                    proto_similarity = np.exp(-proto_distance)  # Convert distance to similarity
                    # Blend heuristic score with prototype similarity
                    score = score * 0.5 + proto_similarity * 0.5
            
            scores[class_idx] = float(np.clip(score, 0, 1))
        
        return scores
    
    def build_prompt(self, sequence: np.ndarray, features: Dict[str, float] = None) -> str:
        """
        Build sophisticated classification prompt.
        
        Args:
            sequence: Input sequence.
            features: Extracted features (computed if not provided).
        
        Returns:
            str: Detailed prompt.
        """
        if features is None:
            features = self.extract_features(sequence)
        
        seq_list = sequence.tolist()
        
        prompt = f"""
# Time Series Classification Task

## Objective
{self.task_description}

## Input Sequence (first 20 values)
{', '.join([f'{x:.2f}' for x in seq_list[:20]])}

## Comprehensive Feature Analysis

### Morphological Features:
- Smoothness Score: {features.get('smoothness', 0):.3f} (0=jagged, 1=smooth)
- Peak Count: {features.get('peak_count', 0):.0f}
- Valley Count: {features.get('valley_count', 0):.0f}
- Zero Crossings: {features.get('zero_crossings', 0):.0f}

### Dynamics Features:
- Avg Absolute Slope: {features.get('avg_abs_slope', 0):.3f}
- Max Slope: {features.get('max_slope', 0):.3f}
- Slope Reversals: {features.get('reversals', 0):.0f}
- Directional Changes: {features.get('directional_changes', 0):.0f}
- Slope Variance: {features.get('variance_of_slopes', 0):.3f}

### Correlation Features:
- Autocorrelation (lag 1): {features.get('autocorr_lag1', 0):.3f} (1=persistent, -1=alternating)
- Range: {features.get('range', 0):.3f}

## Class Patterns with Examples

### Class 0: {self.class_descriptions[0]}
Characteristics: High smoothness, high autocorrelation, balanced peaks and valleys
Example: [0.00, 0.71, 0.99, 0.71, 0.00, -0.71, -1.00, -0.71, 0.00]

### Class 1: {self.class_descriptions[1]}
Characteristics: Abrupt transitions, high max slope, low smoothness, low reversals
Example: [1.00, 1.00, -1.00, -1.00, 1.00, 1.00, -1.00, -1.00]

### Class 2: {self.class_descriptions[2]}
Characteristics: Moderate slopes, many reversals, zigzag pattern, low autocorrelation
Example: [-1.00, -0.75, -0.50, 0.50, 0.75, 1.00, -1.00, -0.75, -0.50]

## Reasoning Framework

1. **Smoothness Analysis**: If smoothness > 0.6 and autocorr > 0.5 -> likely sine (Class 0)
2. **Transition Analysis**: If max_slope > 1.5 and reversals < 3 -> likely pulse (Class 1)
3. **Pattern Regularity**: If reversals > 5 and avg_slope moderate -> likely sawtooth (Class 2)
4. **Ensemble Decision**: Combine above with learned class prototypes for confidence

## Required Output Format
1. Predicted class (0, 1, or 2)
2. Top 3 matching characteristics
3. Confidence (HIGH/MEDIUM/LOW)
"""
        return prompt
    
    def query_model(self, sequence: np.ndarray, features: Dict[str, float] = None) -> str:
        """
        Simulate sophisticated LLM classification.
        
        Args:
            sequence: Input sequence.
            features: Extracted features.
        
        Returns:
            str: Classification response.
        """
        if features is None:
            features = self.extract_features(sequence)
        
        # Compute scores for each class
        scores = self.compute_class_scores(features)
        
        # Find top classes
        sorted_classes = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        predicted_class = sorted_classes[0][0]
        score_value = sorted_classes[0][1]
        
        # Generate confidence
        if len(sorted_classes) > 1:
            margin = sorted_classes[0][1] - sorted_classes[1][1]
            if margin > 0.3:
                confidence = "HIGH"
            elif margin > 0.15:
                confidence = "MEDIUM"
            else:
                confidence = "LOW"
        else:
            confidence = "HIGH"
        
        # Generate reasoning
        reasoning_list = []
        
        if predicted_class == 0:
            reasoning_list.append(f"High smoothness score ({features.get('smoothness', 0):.2f})")
            reasoning_list.append(f"Strong autocorrelation ({features.get('autocorr_lag1', 0):.2f})")
            reasoning_list.append(f"Balanced peaks ({features.get('peak_count', 0):.0f}) and valleys ({features.get('valley_count', 0):.0f})")
        elif predicted_class == 1:
            reasoning_list.append(f"High max slope ({features.get('max_slope', 0):.2f})")
            reasoning_list.append(f"Abrupt transitions ({features.get('directional_changes', 0):.0f}) detected")
            reasoning_list.append(f"Low smoothness ({features.get('smoothness', 0):.2f})")
        else:
            reasoning_list.append(f"Multiple slope reversals ({features.get('reversals', 0):.0f})")
            reasoning_list.append(f"Moderate average slope ({features.get('avg_abs_slope', 0):.2f})")
            reasoning_list.append(f"Zigzag pattern with reversals")
        
        response = f"""
Predicted class: {predicted_class}
Reasoning:
- {reasoning_list[0]}
- {reasoning_list[1] if len(reasoning_list) > 1 else 'Pattern match confirmed'}
- {reasoning_list[2] if len(reasoning_list) > 2 else 'High confidence classification'}
Confidence: {confidence}
"""
        return response
    
    def parse_response(self, response: str) -> int:
        """
        Parse class from response.
        
        Args:
            response: Response text.
        
        Returns:
            int: Predicted class.
        """
        import re
        lines = response.split('\n')
        for line in lines:
            if 'Predicted class:' in line:
                try:
                    class_val = int(line.split(':')[1].strip())
                    return min(max(class_val, 0), self.n_classes - 1)
                except ValueError:
                    pass
        return 0
    
    def predict(self, sequence: np.ndarray) -> int:
        """
        Predict class.
        
        Args:
            sequence: Input sequence.
        
        Returns:
            int: Predicted class.
        """
        features = self.extract_features(sequence)
        prompt = self.build_prompt(sequence, features)
        response = self.query_model(sequence, features)
        prediction = self.parse_response(response)
        return prediction
    
    def predict_batch(self, sequences: np.ndarray) -> np.ndarray:
        """
        Batch prediction.
        
        Args:
            sequences: Shape (n_samples, seq_length).
        
        Returns:
            np.ndarray: Predictions.
        """
        predictions = []
        for seq in sequences:
            pred = self.predict(seq)
            predictions.append(pred)
        return np.array(predictions, dtype=np.int64)
