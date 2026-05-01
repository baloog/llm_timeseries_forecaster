"""
PyTorch Transformer Models for Time Series.

This module implements:
- PositionalEncoding: Sinusoidal positional encoding for sequences
- TimeSeriesTransformerRegressor: Transformer for time series forecasting
- TimeSeriesTransformerClassifier: Transformer for time series classification

Both models use PyTorch's nn.TransformerEncoder with batch_first=True.
"""

import math
import torch
import torch.nn as nn
from typing import Optional


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for Transformer models.
    
    Adds positional information to embeddings using sine and cosine functions
    at different frequencies. Works with batch_first=True tensors.
    
    Args:
        d_model: Dimension of the model (embedding size)
        dropout: Dropout probability (default: 0.1)
        max_len: Maximum sequence length (default: 5000)
    """
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encodings
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # Compute the divisor for the sine/cosine arguments
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            (-math.log(10000.0) / d_model))
        
        # Apply sine to even indices
        pe[:, 0::2] = torch.sin(position * div_term)
        
        # Apply cosine to odd indices
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a parameter, but part of the model state)
        self.register_buffer('pe', pe.unsqueeze(0))  # Shape: (1, max_len, d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply positional encoding to input.
        
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
        
        Returns:
            Tensor with positional encoding added, shape (batch, seq_len, d_model)
        """
        # x shape: (batch, seq_len, d_model)
        # pe[:, :x.size(1)] shape: (1, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TimeSeriesTransformerRegressor(nn.Module):
    """
    Time Series Transformer for forecasting (regression).
    
    Architecture:
    1. Input projection: feature_count → d_model
    2. Positional encoding
    3. Transformer encoder
    4. Mean pooling over sequence
    5. Fully connected layer to single output value
    
    Args:
        input_dim: Number of input features (e.g., 1 for univariate)
        d_model: Dimension of transformer model (default: 64)
        nhead: Number of attention heads (default: 4)
        num_layers: Number of transformer encoder layers (default: 2)
        dim_feedforward: Dimension of feedforward network (default: 128)
        dropout: Dropout probability (default: 0.1)
        activation: Activation function (default: 'relu')
    """
    
    def __init__(
        self,
        input_dim: int = 1,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        activation: str = 'relu'
    ):
        super(TimeSeriesTransformerRegressor, self).__init__()
        
        # Input projection: input_dim → d_model
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model=d_model, dropout=dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True  # Input/output shape: (batch, seq_len, d_model)
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output layer: d_model → 1 (single value for regression)
        self.output_layer = nn.Linear(d_model, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the Transformer regressor.
        
        Args:
            x: Input tensor of shape (batch, seq_len, input_dim)
        
        Returns:
            Predictions of shape (batch, 1)
        """
        # Project input to d_model dimension
        # x: (batch, seq_len, input_dim) → (batch, seq_len, d_model)
        x = self.input_projection(x)
        
        # Add positional encoding
        x = self.positional_encoding(x)
        
        # Apply transformer encoder
        # x: (batch, seq_len, d_model)
        x = self.transformer_encoder(x)
        
        # Pool over sequence dimension (mean pooling)
        # x: (batch, seq_len, d_model) → (batch, d_model)
        x = x.mean(dim=1)
        
        # Output layer
        # x: (batch, d_model) → (batch, 1)
        output = self.output_layer(x)
        
        return output


class TimeSeriesTransformerClassifier(nn.Module):
    """
    Time Series Transformer for classification.
    
    Architecture:
    1. Input projection: feature_count → d_model
    2. Positional encoding
    3. Transformer encoder
    4. Mean pooling over sequence
    5. Fully connected layer to num_classes
    
    Args:
        input_dim: Number of input features (e.g., 1 for univariate)
        num_classes: Number of output classes (default: 3)
        d_model: Dimension of transformer model (default: 64)
        nhead: Number of attention heads (default: 4)
        num_layers: Number of transformer encoder layers (default: 2)
        dim_feedforward: Dimension of feedforward network (default: 128)
        dropout: Dropout probability (default: 0.1)
        activation: Activation function (default: 'relu')
    """
    
    def __init__(
        self,
        input_dim: int = 1,
        num_classes: int = 3,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        activation: str = 'relu'
    ):
        super(TimeSeriesTransformerClassifier, self).__init__()
        
        # Input projection: input_dim → d_model
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model=d_model, dropout=dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True  # Input/output shape: (batch, seq_len, d_model)
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output layer: d_model → num_classes
        self.output_layer = nn.Linear(d_model, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the Transformer classifier.
        
        Args:
            x: Input tensor of shape (batch, seq_len, input_dim)
        
        Returns:
            Logits of shape (batch, num_classes)
        """
        # Project input to d_model dimension
        # x: (batch, seq_len, input_dim) → (batch, seq_len, d_model)
        x = self.input_projection(x)
        
        # Add positional encoding
        x = self.positional_encoding(x)
        
        # Apply transformer encoder
        # x: (batch, seq_len, d_model)
        x = self.transformer_encoder(x)
        
        # Pool over sequence dimension (mean pooling)
        # x: (batch, seq_len, d_model) → (batch, d_model)
        x = x.mean(dim=1)
        
        # Output layer
        # x: (batch, d_model) → (batch, num_classes)
        logits = self.output_layer(x)
        
        return logits
