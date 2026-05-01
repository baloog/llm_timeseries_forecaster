"""Attention-capable Transformer models for isolated synthetic experiments."""

from __future__ import annotations

import copy
import math
from typing import List, Tuple

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for batch-first time series tensors."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        # Register as a buffer so checkpoints store it with the model.
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional information to each timestep embedding."""
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class AttentionEncoderLayer(nn.Module):
    """Transformer encoder layer that exposes per-head attention weights."""

    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        activation: str = "relu",
        batch_first: bool = True,
    ):
        super().__init__()

        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=batch_first,
        )

        # Keep the same module names as PyTorch's default encoder layer so
        # previously trained checkpoints can be reused when compatible.
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        if activation == "gelu":
            self.activation = nn.GELU()
        else:
            self.activation = nn.ReLU()

    def forward(self, src: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the transformed sequence and per-head attention weights."""
        attention_output, attention_weights = self.self_attn(
            src,
            src,
            src,
            need_weights=True,
            average_attn_weights=False,
        )
        src = self.norm1(src + self.dropout1(attention_output))

        feedforward_output = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = self.norm2(src + self.dropout2(feedforward_output))

        return src, attention_weights


class AttentionTransformerEncoder(nn.Module):
    """Stack of attention-aware encoder layers."""

    def __init__(self, encoder_layer: AttentionEncoderLayer, num_layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])

    def forward(self, src: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Return encoded sequence plus attention weights from every layer."""
        attention_weights: List[torch.Tensor] = []
        output = src

        for layer in self.layers:
            output, layer_attention = layer(output)
            attention_weights.append(layer_attention)

        return output, attention_weights


class AttentionTimeSeriesTransformerRegressor(nn.Module):
    """Attention-capable Transformer for time series forecasting."""

    def __init__(
        self,
        input_dim: int = 1,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        activation: str = "relu",
    ):
        super().__init__()

        self.input_projection = nn.Linear(input_dim, d_model)
        self.positional_encoding = PositionalEncoding(d_model=d_model, dropout=dropout)

        encoder_layer = AttentionEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
        )
        self.transformer_encoder = AttentionTransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_layer = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Return regression predictions and encoder attention maps."""
        x = self.input_projection(x)
        x = self.positional_encoding(x)
        x, attention_weights = self.transformer_encoder(x)
        x = x.mean(dim=1)
        output = self.output_layer(x)
        return output, attention_weights


class AttentionTimeSeriesTransformerClassifier(nn.Module):
    """Attention-capable Transformer for time series classification."""

    def __init__(
        self,
        input_dim: int = 1,
        num_classes: int = 3,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        activation: str = "relu",
    ):
        super().__init__()

        self.input_projection = nn.Linear(input_dim, d_model)
        self.positional_encoding = PositionalEncoding(d_model=d_model, dropout=dropout)

        encoder_layer = AttentionEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True,
        )
        self.transformer_encoder = AttentionTransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_layer = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Return class logits and encoder attention maps."""
        x = self.input_projection(x)
        x = self.positional_encoding(x)
        x, attention_weights = self.transformer_encoder(x)
        x = x.mean(dim=1)
        logits = self.output_layer(x)
        return logits, attention_weights
