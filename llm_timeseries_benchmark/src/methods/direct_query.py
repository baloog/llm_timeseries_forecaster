"""
Direct Query method for LLM-based time series analysis.

This module implements a simulated LLM querying approach for time series tasks.
It converts numeric sequences into natural language prompts, passes them through
a heuristic reasoning engine (simulating LLM), and parses the response.

The interface is designed so that a real LLM API (e.g., OpenAI GPT, Claude)
can be easily plugged in later.
"""

import numpy as np
from typing import List, Dict, Any


class DirectQueryForecasting:
    """
    Direct query method for time series forecasting.
    
    This method:
    1. Converts a numeric sequence into a textual prompt
    2. Queries a simulated LLM (using heuristic logic)
    3. Parses the response to extract numeric predictions
    
    Later, this can be extended to use real LLM APIs.
    """
    
    def __init__(self, task_description: str = ""):
        """
        Initialize the Direct Query forecasting method.
        
        Args:
            task_description: Optional task description to include in prompts.
        
        Example:
            >>> method = DirectQueryForecasting()
        """
        self.task_description = task_description or "Forecast the next value in this time series."
    
    def build_prompt(self, sequence: np.ndarray) -> str:
        """
        Convert a numeric sequence into a text prompt.
        
        Args:
            sequence: Input time series of shape (seq_length,).
        
        Returns:
            str: Text prompt describing the sequence.
        
        Example:
            >>> seq = np.array([1, 2, 3, 4, 5])
            >>> prompt = method.build_prompt(seq)
        """
        seq_list = sequence.tolist()
        
        # Calculate simple statistics for the prompt
        mean_val = np.mean(sequence)
        trend = sequence[-1] - sequence[0]
        
        prompt = f"""
Task: {self.task_description}

Sequence: {', '.join([f'{x:.2f}' for x in seq_list])}

Statistics:
- Mean: {mean_val:.2f}
- Last value: {sequence[-1]:.2f}
- Trend (last - first): {trend:.2f}

Based on the pattern and trend, predict the next value.
"""
        return prompt
    
    def query_model(self, prompt: str) -> str:
        """
        Simulate an LLM query using heuristic logic.
        
        In a real implementation, this would call an LLM API.
        For now, we use simple heuristics to generate predictions.
        
        Args:
            prompt: Text prompt to query.
        
        Returns:
            str: Simulated LLM response with prediction.
        
        Note:
            This is a placeholder that uses heuristics. To integrate a real LLM:
            - Replace with: response = openai.ChatCompletion.create(...)
            - Or: response = anthropic.messages.create(...)
        """
        # Heuristic: Extract sequence from prompt and compute next value
        lines = prompt.split('\n')
        sequence_line = [l for l in lines if 'Sequence:' in l][0]
        
        # Parse sequence values
        seq_str = sequence_line.split('Sequence:')[1].strip()
        values = [float(x.strip()) for x in seq_str.split(',')]
        
        # Heuristic prediction: use linear extrapolation from last two points
        if len(values) >= 2:
            last_diff = values[-1] - values[-2]
            next_value = values[-1] + last_diff
        else:
            next_value = values[-1]
        
        response = f"""
Based on the sequence pattern, the next value is likely: {next_value:.2f}

Reasoning: The sequence shows a trend. Extrapolating from recent values,
the predicted next value would be approximately {next_value:.2f}.
"""
        return response
    
    def parse_response(self, response: str) -> float:
        """
        Extract numeric prediction from LLM response.
        
        Args:
            response: Text response from query_model().
        
        Returns:
            float: Extracted numeric prediction.
        
        Example:
            >>> prediction = method.parse_response(response)
        """
        # Find the line with "next value is likely:"
        lines = response.split('\n')
        for line in lines:
            if 'next value is likely:' in line.lower():
                # Extract number from the line
                parts = line.split(':')
                if len(parts) > 1:
                    try:
                        value = float(parts[-1].strip())
                        return value
                    except ValueError:
                        pass
        
        # Fallback: try to find any float in the response
        import re
        numbers = re.findall(r'-?\d+\.?\d*', response)
        if numbers:
            return float(numbers[0])
        
        return 0.0
    
    def predict(self, sequence: np.ndarray) -> float:
        """
        Predict next value for a sequence.
        
        Args:
            sequence: Input sequence of shape (seq_length,).
        
        Returns:
            float: Predicted next value.
        
        Example:
            >>> next_value = method.predict(X_test[0])
        """
        prompt = self.build_prompt(sequence)
        response = self.query_model(prompt)
        prediction = self.parse_response(response)
        return prediction
    
    def predict_batch(self, sequences: np.ndarray) -> np.ndarray:
        """
        Predict next values for a batch of sequences.
        
        Args:
            sequences: Input sequences of shape (n_samples, seq_length).
        
        Returns:
            np.ndarray: Predictions of shape (n_samples,).
        """
        predictions = []
        for seq in sequences:
            pred = self.predict(seq)
            predictions.append(pred)
        return np.array(predictions, dtype=np.float32)


class DirectQueryClassification:
    """
    Improved Direct Query method for time series classification.
    
    Uses pattern-based feature extraction and class prototype matching.
    
    Approach:
    1. Extract meaningful statistics from sequences (mean, std, peaks, 
       zero crossings, average slope, sign changes, periodicity hints)
    2. Learn class prototypes during training
    3. Classify test sequences by computing similarity to each prototype
    4. Predict class with highest similarity score
    
    This creates a more robust heuristic classifier than simple thresholds.
    """
    
    def __init__(self, n_classes: int = 3, task_description: str = ""):
        """
        Initialize Direct Query classification method.
        
        Args:
            n_classes: Number of classes. Defaults to 3.
            task_description: Optional task description.
        
        Example:
            >>> method = DirectQueryClassification(n_classes=3)
        """
        self.n_classes = n_classes
        self.task_description = task_description or "Classify this time series into one of the given classes."
        
        # Class descriptions (improved)
        self.class_descriptions = {
            0: "smooth sine-like oscillation with high periodicity",
            1: "pulse-like pattern with distinct transitions and amplitude changes",
            2: "sawtooth-like zigzag pattern with directional trends"
        }
        
        # Class prototypes (learned from training data)
        self.class_prototypes = {}  # Dict[class_idx] -> feature_dict
        self.feature_names = [
            'mean', 'std', 'min', 'max', 'range', 
            'peak_count', 'zero_crossing_count', 'avg_slope',
            'slope_sign_changes', 'autocorrelation_lag1', 'smoothness'
        ]
    
    def extract_features(self, sequence: np.ndarray) -> Dict[str, float]:
        """
        Extract meaningful statistical features from a sequence.
        
        These features are designed to distinguish between different waveform types:
        - Smoothness/periodicity features for sine waves
        - Transition/peak features for pulse/square waves
        - Slope/trend features for sawtooth waves
        
        Args:
            sequence: Input sequence.
        
        Returns:
            Dict: Extracted features.
        """
        sequence = np.asarray(sequence, dtype=np.float32).flatten()
        
        # Basic statistics
        features = {
            'mean': float(np.mean(sequence)),
            'std': float(np.std(sequence)),
            'min': float(np.min(sequence)),
            'max': float(np.max(sequence)),
            'range': float(np.max(sequence) - np.min(sequence)),
        }
        
        # Peak count: count local maxima
        if len(sequence) > 2:
            peaks = np.sum((sequence[1:-1] > sequence[:-2]) & 
                          (sequence[1:-1] > sequence[2:]))
            features['peak_count'] = float(peaks)
        else:
            features['peak_count'] = 0.0
        
        # Zero crossing count: count sign changes in differences
        if len(sequence) > 1:
            diffs = np.diff(sequence)
            zero_crossings = np.sum(np.diff(np.sign(diffs)) != 0)
            features['zero_crossing_count'] = float(zero_crossings)
        else:
            features['zero_crossing_count'] = 0.0
        
        # Average slope magnitude
        if len(sequence) > 1:
            slopes = np.abs(np.diff(sequence))
            features['avg_slope'] = float(np.mean(slopes))
        else:
            features['avg_slope'] = 0.0
        
        # Slope sign changes: how many times slope changes direction
        if len(sequence) > 2:
            diffs = np.diff(sequence)
            slope_sign_changes = np.sum(np.diff(np.sign(diffs)) != 0)
            features['slope_sign_changes'] = float(slope_sign_changes)
        else:
            features['slope_sign_changes'] = 0.0
        
        # Autocorrelation at lag 1: measures smoothness/persistence
        if len(sequence) > 1:
            mean_centered = sequence - np.mean(sequence)
            if np.std(sequence) > 0:
                autocorr = np.mean(mean_centered[:-1] * mean_centered[1:]) / np.var(sequence)
            else:
                autocorr = 0.0
            features['autocorrelation_lag1'] = float(autocorr)
        else:
            features['autocorrelation_lag1'] = 0.0
        
        # Smoothness: inverse of average absolute second derivative
        if len(sequence) > 2:
            second_diffs = np.abs(np.diff(np.diff(sequence)))
            smoothness = 1.0 / (1.0 + np.mean(second_diffs))
            features['smoothness'] = float(smoothness)
        else:
            features['smoothness'] = 0.5
        
        return features
    
    def fit(self, data: np.ndarray, labels: np.ndarray) -> 'DirectQueryClassification':
        """
        Learn class prototypes from training data.
        
        For each class, compute aggregate feature statistics.
        
        Args:
            data: Training sequences of shape (n_samples, seq_length).
            labels: Class labels of shape (n_samples,).
        
        Returns:
            DirectQueryClassification: Self for method chaining.
        """
        # Extract features for all training samples
        all_features = [self.extract_features(seq) for seq in data]
        
        # For each class, compute mean feature vector
        for class_idx in range(self.n_classes):
            class_mask = labels == class_idx
            class_features = [all_features[i] for i in range(len(all_features)) if class_mask[i]]
            
            if len(class_features) > 0:
                # Average features across class samples
                prototype = {}
                for feature_name in self.feature_names:
                    values = [f[feature_name] for f in class_features]
                    prototype[feature_name] = float(np.mean(values))
                
                self.class_prototypes[class_idx] = prototype
        
        return self
    
    def compute_similarity(self, features: Dict[str, float], 
                          prototype: Dict[str, float]) -> float:
        """
        Compute similarity between feature vector and prototype.
        
        Uses normalized Euclidean distance (smaller = more similar).
        
        Args:
            features: Feature dictionary for a sample.
            prototype: Prototype feature dictionary.
        
        Returns:
            float: Similarity score (higher is more similar).
        """
        # Compute normalized L2 distance
        distance = 0.0
        for feature_name in self.feature_names:
            if feature_name in features and feature_name in prototype:
                val = features[feature_name]
                proto_val = prototype[feature_name]
                
                # Normalize by max expected value for each feature
                # to give equal weight to different features
                norm_factors = {
                    'peak_count': 20.0,
                    'zero_crossing_count': 20.0,
                    'avg_slope': 2.0,
                    'slope_sign_changes': 20.0,
                    'range': 3.0,
                    'smoothness': 1.0,
                    'autocorrelation_lag1': 1.0,
                    'std': 1.0,
                    'mean': 2.0,
                    'min': 3.0,
                    'max': 3.0,
                }
                
                norm_factor = norm_factors.get(feature_name, 1.0)
                normalized_dist = ((val - proto_val) / (norm_factor + 1e-6)) ** 2
                distance += normalized_dist
        
        # Convert distance to similarity (exponential decay)
        similarity = np.exp(-distance)
        return float(similarity)
    
    def build_prompt(self, sequence: np.ndarray, features: Dict[str, float] = None) -> str:
        """
        Build classification prompt with extracted features.
        
        Args:
            sequence: Input sequence.
            features: Extracted features (computed if not provided).
        
        Returns:
            str: Text prompt.
        """
        if features is None:
            features = self.extract_features(sequence)
        
        seq_list = sequence.tolist()
        
        prompt = f"""
Task: {self.task_description}

Sequence (first 20 values): {', '.join([f'{x:.2f}' for x in seq_list[:20]])}

Extracted Features:
- Mean: {features.get('mean', 0):.3f}
- Std Dev: {features.get('std', 0):.3f}
- Range: {features.get('range', 0):.3f}
- Peaks: {features.get('peak_count', 0):.0f}
- Zero Crossings: {features.get('zero_crossing_count', 0):.0f}
- Avg Slope: {features.get('avg_slope', 0):.3f}
- Slope Sign Changes: {features.get('slope_sign_changes', 0):.0f}
- Autocorrelation: {features.get('autocorrelation_lag1', 0):.3f}
- Smoothness: {features.get('smoothness', 0):.3f}

Possible classes:
"""
        for i in range(self.n_classes):
            if i in self.class_descriptions:
                prompt += f"- Class {i}: {self.class_descriptions[i]}\n"
            else:
                prompt += f"- Class {i}: Pattern {i}\n"
        
        prompt += "\nBased on feature analysis, which class best describes this sequence?"
        return prompt
    
    def query_model(self, sequence: np.ndarray, features: Dict[str, float] = None) -> str:
        """
        Simulate LLM query for classification using similarity matching.
        
        Args:
            sequence: Input sequence.
            features: Extracted features (computed if not provided).
        
        Returns:
            str: Simulated response with classification.
        """
        if features is None:
            features = self.extract_features(sequence)
        
        # Compute similarity to each class prototype
        similarities = {}
        for class_idx in range(self.n_classes):
            if class_idx in self.class_prototypes:
                sim = self.compute_similarity(features, self.class_prototypes[class_idx])
                similarities[class_idx] = sim
            else:
                # If no prototype learned, use simple feature-based heuristic
                similarities[class_idx] = self._heuristic_score(features, class_idx)
        
        # Find class with highest similarity
        predicted_class = max(similarities.keys(), key=lambda k: similarities[k])
        confidence_score = similarities[predicted_class]
        
        # Generate reasoning based on features
        reasoning_lines = []
        if features['autocorrelation_lag1'] > 0.5 and features['smoothness'] > 0.6:
            reasoning_lines.append("- High autocorrelation and smoothness suggest regular oscillation (sine-like)")
        if features['peak_count'] > 5 and features['zero_crossing_count'] > 5:
            reasoning_lines.append("- Multiple peaks and zero crossings suggest oscillatory behavior")
        if features['slope_sign_changes'] > 3:
            reasoning_lines.append("- Frequent slope changes suggest transitions or zigzag pattern")
        if features['avg_slope'] > 0.3:
            reasoning_lines.append("- High average slope suggests strong directional trend")
        
        reasoning = "\n".join(reasoning_lines) if reasoning_lines else "- Pattern matches learned class prototype"
        
        response = f"""
Based on pattern analysis and learned prototypes, this sequence appears to be: Class {predicted_class}

Feature Analysis:
{reasoning}

Confidence: {confidence_score:.2%}
"""
        return response
    
    def _heuristic_score(self, features: Dict[str, float], class_idx: int) -> float:
        """
        Fallback heuristic scoring when no prototypes available.
        
        Args:
            features: Feature dictionary.
            class_idx: Class index.
        
        Returns:
            float: Heuristic score for this class.
        """
        score = 0.0
        
        if class_idx == 0:
            # Class 0: Sine-like (high smoothness, autocorr, low slope changes)
            score = features.get('smoothness', 0.5) * 0.4
            score += (1.0 - np.abs(features.get('autocorrelation_lag1', 0))) * 0.3
            score += (1.0 - features.get('slope_sign_changes', 0) / 10.0) * 0.3
        
        elif class_idx == 1:
            # Class 1: Pulse/square-like (high slope changes, moderate peaks)
            score = (features.get('peak_count', 0) / 10.0) * 0.4
            score += (features.get('slope_sign_changes', 0) / 10.0) * 0.6
        
        else:  # class_idx == 2
            # Class 2: Sawtooth-like (high avg slope, sawtooth pattern)
            score = np.clip(features.get('avg_slope', 0), 0, 1) * 0.5
            score += (features.get('zero_crossing_count', 0) / 10.0) * 0.5
        
        return float(np.clip(score, 0, 1))
    
    def parse_response(self, response: str) -> int:
        """
        Extract class prediction from response.
        
        Args:
            response: Text response.
        
        Returns:
            int: Predicted class.
        """
        import re
        numbers = re.findall(r'Class (\d+)', response)
        if numbers:
            return int(numbers[0])
        return 0
    
    def predict(self, sequence: np.ndarray) -> int:
        """
        Predict class for a sequence.
        
        Args:
            sequence: Input sequence.
        
        Returns:
            int: Predicted class.
        """
        # Extract features
        features = self.extract_features(sequence)
        
        # Build prompt (for logging/debugging purposes)
        prompt = self.build_prompt(sequence, features)
        
        # Query model
        response = self.query_model(sequence, features)
        
        # Parse response
        prediction = self.parse_response(response)
        
        # Clamp to valid range
        return min(max(prediction, 0), self.n_classes - 1)
    
    def predict_batch(self, sequences: np.ndarray) -> np.ndarray:
        """
        Predict classes for a batch.
        
        Args:
            sequences: Shape (n_samples, seq_length).
        
        Returns:
            np.ndarray: Predictions of shape (n_samples,).
        """
        predictions = []
        for seq in sequences:
            pred = self.predict(seq)
            predictions.append(pred)
        return np.array(predictions, dtype=np.int64)
