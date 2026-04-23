"""
LSTM baseline model for the LLM timeseries benchmark project.

This module implements a simple but effective LSTM model for both forecasting
and classification tasks, serving as a classical deep learning baseline for
comparison with LLM-based approaches.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, Optional
from pathlib import Path


class LSTMModel(nn.Module):
    """
    Simple LSTM model for time series forecasting and classification.
    
    Architecture:
    - 1-2 LSTM layers with configurable hidden size
    - Optional dropout for regularization
    - Dense output layer adapted to task (regression or classification)
    """
    
    def __init__(self, 
                 input_size: int,
                 hidden_size: int = 64,
                 n_layers: int = 1,
                 output_size: int = 1,
                 task: str = 'forecasting',
                 dropout: float = 0.2):
        """
        Initialize LSTM model.
        
        Args:
            input_size: Number of features in the input sequence.
            hidden_size: Number of hidden units in LSTM. Defaults to 64.
            n_layers: Number of LSTM layers. Defaults to 1.
            output_size: Size of output (1 for forecasting, n_classes for classification).
            task: Task type ('forecasting' or 'classification'). Defaults to 'forecasting'.
            dropout: Dropout rate. Defaults to 0.2.
        
        Example:
            >>> model = LSTMModel(input_size=10, hidden_size=64, output_size=1)
        """
        super(LSTMModel, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.n_layers = n_layers
        self.output_size = output_size
        self.task = task
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0
        )
        
        # Output layer
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor of shape (batch_size, seq_length, input_size).
        
        Returns:
            torch.Tensor: Output predictions.
                - For forecasting: shape (batch_size, output_size)
                - For classification: shape (batch_size, n_classes)
        """
        # x shape: (batch_size, seq_length, input_size)
        
        # LSTM forward
        lstm_out, (h_n, c_n) = self.lstm(x)
        # lstm_out shape: (batch_size, seq_length, hidden_size)
        
        # Use only the last output
        last_output = lstm_out[:, -1, :]  # (batch_size, hidden_size)
        
        # Fully connected layer
        output = self.fc(last_output)  # (batch_size, output_size)
        
        return output


class LSTMTrainer:
    """
    Trainer class for LSTM models.
    
    Handles training, validation, and inference for LSTM models on time series tasks.
    """
    
    def __init__(self,
                 model: LSTMModel,
                 task: str = 'forecasting',
                 device: str = 'cpu',
                 learning_rate: float = 0.001):
        """
        Initialize trainer.
        
        Args:
            model: LSTM model instance.
            task: Task type ('forecasting' or 'classification').
            device: Device to use ('cpu' or 'cuda').
            learning_rate: Learning rate for optimizer. Defaults to 0.001.
        
        Example:
            >>> model = LSTMModel(input_size=10)
            >>> trainer = LSTMTrainer(model, task='forecasting')
        """
        self.model = model.to(device)
        self.task = task
        self.device = device
        
        # Loss function based on task
        if task == 'forecasting':
            self.criterion = nn.MSELoss()
        else:  # classification
            self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    def train_epoch(self, X_train: np.ndarray, y_train: np.ndarray, 
                   batch_size: int = 32) -> float:
        """
        Train for one epoch.
        
        Args:
            X_train: Training input data of shape (n_samples, seq_length, input_size).
            y_train: Training target data.
            batch_size: Batch size for training. Defaults to 32.
        
        Returns:
            float: Average loss for the epoch.
        """
        self.model.train()
        
        n_samples = len(X_train)
        total_loss = 0.0
        
        # Shuffle data
        indices = np.random.permutation(n_samples)
        X_train_shuffled = X_train[indices]
        y_train_shuffled = y_train[indices]
        
        # Mini-batch training
        for i in range(0, n_samples, batch_size):
            # Get batch
            X_batch = X_train_shuffled[i:i+batch_size]
            y_batch = y_train_shuffled[i:i+batch_size]
            
            # Convert to tensors
            X_tensor = torch.from_numpy(X_batch).float().to(self.device)
            y_tensor = torch.from_numpy(y_batch).to(self.device)

            if self.task == 'forecasting':
                y_tensor = y_tensor.float()
            else:
                y_tensor = y_tensor.long()
            
            # Forward pass
            predictions = self.model(X_tensor)
            
            # Compute loss
            loss = self.criterion(predictions, y_tensor)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / max(int(np.ceil(n_samples / batch_size)), 1)
        return avg_loss
    
    def validate(self, X_val: np.ndarray, y_val: np.ndarray) -> float:
        """
        Validate the model.
        
        Args:
            X_val: Validation input data.
            y_val: Validation target data.
        
        Returns:
            float: Average validation loss.
        """
        self.model.eval()
        
        with torch.no_grad():
            X_tensor = torch.from_numpy(X_val).float().to(self.device)
            y_tensor = torch.from_numpy(y_val).to(self.device)

            if self.task == 'forecasting':
                y_tensor = y_tensor.float()
            else:
                y_tensor = y_tensor.long()
            
            predictions = self.model(X_tensor)
            loss = self.criterion(predictions, y_tensor)
        
        return loss.item()
    
    def train(self, 
              X_train: np.ndarray, 
              y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None,
              y_val: Optional[np.ndarray] = None,
              epochs: int = 50,
              batch_size: int = 32,
              verbose: bool = True) -> dict:
        """
        Full training loop.
        
        Args:
            X_train: Training input data.
            y_train: Training target data.
            X_val: Optional validation input data.
            y_val: Optional validation target data.
            epochs: Number of epochs. Defaults to 50.
            batch_size: Batch size. Defaults to 32.
            verbose: Whether to print training progress. Defaults to True.
        
        Returns:
            dict: Training history with keys 'train_loss', 'val_loss'.
        
        Example:
            >>> history = trainer.train(X_train, y_train, X_val, y_val, epochs=50)
        """
        history = {'train_loss': [], 'val_loss': []}
        
        for epoch in range(epochs):
            # Train
            train_loss = self.train_epoch(X_train, y_train, batch_size)
            history['train_loss'].append(train_loss)
            
            # Validate if data provided
            if X_val is not None and y_val is not None:
                val_loss = self.validate(X_val, y_val)
                history['val_loss'].append(val_loss)
                
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} - "
                          f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            else:
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}")
        
        return history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Input data of shape (n_samples, seq_length, input_size).
        
        Returns:
            np.ndarray: Model predictions.
        
        Example:
            >>> predictions = trainer.predict(X_test)
        """
        self.model.eval()
        
        with torch.no_grad():
            X_tensor = torch.from_numpy(X).float().to(self.device)
            predictions = self.model(X_tensor)
        
        return predictions.cpu().numpy()
    
    def save_model(self, path: str) -> None:
        """
        Save model checkpoint.
        
        Args:
            path: Path to save the model.
        
        Example:
            >>> trainer.save_model('outputs/checkpoints/lstm_model.pth')
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
    
    def load_model(self, path: str) -> None:
        """
        Load model checkpoint.
        
        Args:
            path: Path to load the model from.
        
        Example:
            >>> trainer.load_model('outputs/checkpoints/lstm_model.pth')
        """
        self.model.load_state_dict(torch.load(path, map_location=self.device))
