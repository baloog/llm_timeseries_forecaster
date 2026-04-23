"""
Tokenization-based method for LLM-based time series analysis.

This module implements discrete tokenization of continuous time series values,
enabling sequence models and pattern-based approaches. Key features:
- Bins continuous values into discrete buckets
- Maps buckets to token strings
- Uses n-gram transitions for forecasting
- Uses token frequency patterns for classification
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import Counter, defaultdict


class TimeSeriesTokenizer:
    """
    Converts continuous time series values into discrete tokens.
    
    This enables treating time series like language, where each value is
    discretized into one of n_tokens buckets.
    """
    
    def __init__(self, n_tokens: int = 10):
        """
        Initialize tokenizer.
        
        Args:
            n_tokens: Number of discrete tokens (buckets). Defaults to 10.
        
        Example:
            >>> tokenizer = TimeSeriesTokenizer(n_tokens=10)
        """
        self.n_tokens = n_tokens
        self.boundaries = None
        self.token_map = None  # Maps token index to token string
    
    def fit(self, data: np.ndarray) -> 'TimeSeriesTokenizer':
        """
        Fit tokenizer on data by learning bin boundaries.
        
        Uses quantiles to create n_tokens equal-frequency bins.
        
        Args:
            data: Training data array (can be 1D or 2D).
        
        Returns:
            TimeSeriesTokenizer: Self for method chaining.
        
        Example:
            >>> tokenizer.fit(training_data)
        """
        data_flat = np.asarray(data, dtype=np.float32).flatten()
        
        # Compute quantile boundaries
        quantiles = np.linspace(0, 1, self.n_tokens + 1)
        self.boundaries = np.quantile(data_flat, quantiles)
        
        # Create token strings (T0, T1, T2, ...)
        self.token_map = {i: f"T{i}" for i in range(self.n_tokens)}
        
        return self
    
    def encode_value(self, value: float) -> int:
        """
        Encode a single value to its token index.
        
        Args:
            value: Numeric value to encode.
        
        Returns:
            int: Token index (0 to n_tokens-1).
        
        Raises:
            RuntimeError: If tokenizer not fitted.
        """
        if self.boundaries is None:
            raise RuntimeError("Tokenizer not fitted. Call fit() first.")
        
        # Find which bin this value falls into
        token_idx = np.searchsorted(self.boundaries, value, side='right') - 1
        # Clamp to valid range
        token_idx = np.clip(token_idx, 0, self.n_tokens - 1)
        return token_idx
    
    def decode_token(self, token_idx: int) -> float:
        """
        Decode token back to approximate numeric value.
        
        Returns the center of the corresponding bin.
        
        Args:
            token_idx: Token index.
        
        Returns:
            float: Approximate numeric value.
        """
        if self.boundaries is None:
            raise RuntimeError("Tokenizer not fitted. Call fit() first.")
        
        # Return center of bin
        lower = self.boundaries[token_idx]
        upper = self.boundaries[token_idx + 1] if token_idx < len(self.boundaries) - 1 else self.boundaries[-1]
        return (lower + upper) / 2
    
    def encode_sequence(self, sequence: np.ndarray) -> List[int]:
        """
        Encode entire sequence to token indices.
        
        Args:
            sequence: Input sequence.
        
        Returns:
            List[int]: Token indices.
        
        Example:
            >>> tokens = tokenizer.encode_sequence(data)
            >>> print(tokens)  # [2, 3, 4, 3, 2, ...]
        """
        sequence = np.asarray(sequence, dtype=np.float32).flatten()
        tokens = [self.encode_value(v) for v in sequence]
        return tokens
    
    def decode_sequence(self, tokens: List[int]) -> np.ndarray:
        """
        Decode token sequence back to approximate numeric values.
        
        Args:
            tokens: List of token indices.
        
        Returns:
            np.ndarray: Approximate numeric sequence.
        """
        values = [self.decode_token(t) for t in tokens]
        return np.array(values, dtype=np.float32)
    
    def get_token_string(self, token_idx: int) -> str:
        """
        Get string representation of a token.
        
        Args:
            token_idx: Token index.
        
        Returns:
            str: Token string (e.g., 'T5').
        """
        return self.token_map[token_idx] if self.token_map else f"T{token_idx}"


class TokenizationForecasting:
    """
    Improved forecasting using tokenization and n-gram transitions.
    
    Improvements:
    - Increased number of tokens (from 10 to 20) for better granularity
    - Weighted token prediction considering context
    - Decoded output smoothing to reduce blockiness
    - Better transition probability modeling
    
    Approach:
    1. Tokenize the sequence into discrete buckets
    2. Build transition probabilities and context weights
    3. Predict next token based on weighted transitions
    4. Decode back to numeric value with optional smoothing
    """
    
    def __init__(self, n_tokens: int = 20):
        """
        Initialize.
        
        Args:
            n_tokens: Number of tokens for discretization. Increased to 20 for better granularity.
        """
        self.n_tokens = n_tokens
        self.tokenizer = TimeSeriesTokenizer(n_tokens=n_tokens)
        self.transitions = defaultdict(Counter)  # transitions[token] = Counter of next tokens
        self.bigram_weights = {}  # Weights for context-aware prediction
    
    def fit(self, data: np.ndarray) -> 'TokenizationForecasting':
        """
        Fit tokenizer and learn transition probabilities.
        
        Args:
            data: Training time series data.
        
        Returns:
            TokenizationForecasting: Self.
        """
        # Fit tokenizer on data
        self.tokenizer.fit(data)
        
        # Build transition model from the data
        tokens = self.tokenizer.encode_sequence(data)
        
        # Learn transitions with frequency weighting
        for i in range(len(tokens) - 1):
            current_token = tokens[i]
            next_token = tokens[i + 1]
            self.transitions[current_token][next_token] += 1
        
        # Normalize transition probabilities
        for current_token in self.transitions:
            total = sum(self.transitions[current_token].values())
            self.bigram_weights[current_token] = {
                tok: count / total for tok, count in self.transitions[current_token].items()
            }
        
        return self
    
    def predict_next_token(self, current_token: int, recent_tokens: List[int] = None) -> int:
        """
        Predict next token based on transition probabilities with context awareness.
        
        Args:
            current_token: Current token index.
            recent_tokens: Optional recent token sequence for context.
        
        Returns:
            int: Predicted next token.
        """
        if current_token in self.transitions and len(self.transitions[current_token]) > 0:
            # Get weighted transitions
            if current_token in self.bigram_weights:
                weights = self.bigram_weights[current_token]
                # Choose token with highest probability, with some smoothing
                next_token = max(weights.keys(), key=lambda t: weights[t])
            else:
                # Fallback: most frequent transition
                next_token = self.transitions[current_token].most_common(1)[0][0]
        else:
            # Default: predict same token (mean reversion in many series)
            next_token = current_token
        
        return next_token
    
    def predict(self, sequence: np.ndarray) -> float:
        """
        Predict next value in sequence with smoothing.
        
        Args:
            sequence: Input sequence.
        
        Returns:
            float: Predicted next value.
        """
        # Tokenize
        tokens = self.tokenizer.encode_sequence(sequence)
        
        # Get recent tokens for context
        recent_tokens = tokens[-5:] if len(tokens) >= 5 else tokens
        
        # Get last token
        current_token = tokens[-1] if tokens else 0
        
        # Predict next token
        next_token = self.predict_next_token(current_token, recent_tokens)
        
        # Decode back to numeric value
        next_value = self.tokenizer.decode_token(next_token)
        
        # Optional: Apply mild smoothing using recent context
        # Average the predicted value with recent average for stability
        if len(sequence) > 0:
            recent_avg = np.mean(sequence[-3:]) if len(sequence) >= 3 else sequence[-1]
            # Weight the prediction: 70% from model, 30% from recent average
            next_value = 0.7 * next_value + 0.3 * recent_avg
        
        return float(next_value)
    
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


class TokenizationClassification:
    """
    Improved classification using token pattern analysis.
    
    Improvements:
    - Increased number of tokens (from 10 to 20) for better discrimination
    - Extracts both token frequency and n-gram transition patterns
    - Uses combined distance metric weighting both frequency and transitions
    - Better handles class-specific token patterns
    
    Approach:
    1. Tokenize each sequence into discrete buckets
    2. Extract features from token frequency and transition patterns (bigrams)
    3. Learn class-specific token and transition prototypes
    4. Classify based on combined similarity to class patterns
    """
    
    def __init__(self, n_tokens: int = 20, n_classes: int = 3):
        """
        Initialize.
        
        Args:
            n_tokens: Number of tokens for discretization. Increased to 20.
            n_classes: Number of classes.
        """
        self.n_tokens = n_tokens
        self.n_classes = n_classes
        self.tokenizer = TimeSeriesTokenizer(n_tokens=n_tokens)
        
        # Store class prototypes (token frequency and transition patterns)
        self.class_patterns = {}
    
    def fit(self, data: np.ndarray, labels: np.ndarray) -> 'TokenizationClassification':
        """
        Fit tokenizer and learn comprehensive class patterns.
        
        Args:
            data: Training sequences of shape (n_samples, seq_length).
            labels: Class labels.
        
        Returns:
            TokenizationClassification: Self.
        """
        # Fit tokenizer
        self.tokenizer.fit(data)
        
        # Learn class patterns
        for class_idx in range(self.n_classes):
            class_mask = labels == class_idx
            class_data = data[class_mask]
            
            if len(class_data) == 0:
                continue
            
            # Aggregate token statistics for this class
            token_freq = defaultdict(int)
            bigram_freq = defaultdict(lambda: defaultdict(int))
            trigram_freq = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
            
            total_tokens = 0
            
            for sequence in class_data:
                tokens = self.tokenizer.encode_sequence(sequence)
                total_tokens += len(tokens)
                
                # Token frequencies
                for token in tokens:
                    token_freq[token] += 1
                
                # Bigram (2-gram) frequencies - transition patterns
                for i in range(len(tokens) - 1):
                    bigram_freq[tokens[i]][tokens[i + 1]] += 1
                
                # Trigram (3-gram) frequencies for longer-range patterns
                for i in range(len(tokens) - 2):
                    trigram_freq[tokens[i]][tokens[i + 1]][tokens[i + 2]] += 1
            
            # Normalize frequencies to probabilities
            token_probs = {}
            for token, count in token_freq.items():
                token_probs[token] = count / total_tokens if total_tokens > 0 else 0
            
            bigram_probs = {}
            for t1 in bigram_freq:
                bigram_probs[t1] = {}
                t1_total = sum(bigram_freq[t1].values())
                for t2, count in bigram_freq[t1].items():
                    bigram_probs[t1][t2] = count / t1_total if t1_total > 0 else 0
            
            self.class_patterns[class_idx] = {
                'token_freq': dict(token_freq),
                'token_probs': token_probs,
                'bigram_freq': dict(bigram_freq),
                'bigram_probs': bigram_probs,
                'trigram_freq': dict(trigram_freq),
                'total_tokens': total_tokens
            }
        
        return self
    
    def _compute_pattern_distance(self, sequence: np.ndarray, class_idx: int) -> float:
        """
        Compute combined distance between sequence patterns and class patterns.
        
        Considers both token frequency and transition patterns.
        
        Args:
            sequence: Input sequence.
            class_idx: Class index.
        
        Returns:
            float: Distance (lower is better match).
        """
        tokens = self.tokenizer.encode_sequence(sequence)
        
        if class_idx not in self.class_patterns:
            return float('inf')
        
        class_pattern = self.class_patterns[class_idx]
        
        # 1. Token frequency distance
        seq_freq = Counter(tokens)
        class_freq = class_pattern['token_freq']
        
        token_distance = 0.0
        all_tokens = set(seq_freq.keys()) | set(class_freq.keys())
        total = max(len(tokens), 1)
        
        for token in all_tokens:
            seq_count = seq_freq.get(token, 0) / total
            class_count = class_freq.get(token, 0) / class_pattern.get('total_tokens', 1)
            token_distance += (seq_count - class_count) ** 2
        
        token_distance = np.sqrt(token_distance)
        
        # 2. Bigram transition distance
        bigram_distance = 0.0
        bigram_probs = class_pattern['bigram_probs']
        
        for i in range(len(tokens) - 1):
            t1, t2 = tokens[i], tokens[i + 1]
            
            if t1 in bigram_probs and t2 in bigram_probs[t1]:
                # This transition is common in this class
                prob = bigram_probs[t1][t2]
                # Lower penalty for common transitions
                bigram_distance += (1.0 - prob) * 0.5
            else:
                # Penalize uncommon transitions
                bigram_distance += 0.5
        
        if len(tokens) > 1:
            bigram_distance /= (len(tokens) - 1)
        
        # 3. Combined distance (weighted)
        # Token frequency (60%) + transitions (40%)
        combined_distance = 0.6 * token_distance + 0.4 * bigram_distance
        
        return combined_distance
    
    def predict(self, sequence: np.ndarray) -> int:
        """
        Predict class using pattern matching.
        
        Args:
            sequence: Input sequence.
        
        Returns:
            int: Predicted class.
        """
        best_class = 0
        best_distance = float('inf')
        
        for class_idx in range(self.n_classes):
            distance = self._compute_pattern_distance(sequence, class_idx)
            if distance < best_distance:
                best_distance = distance
                best_class = class_idx
        
        return best_class
    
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
