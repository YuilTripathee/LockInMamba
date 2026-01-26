#!/usr/bin/env python3
"""
CNN Feature Extractor for MK2 Baseline
Supports both 1D and 2D CNN for feature extraction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class CNN1DFeatureExtractor(nn.Module):
    """
    1D CNN for temporal feature extraction.
    
    Input: (batch, seq_len, num_features) where num_features = 65
    Output: (batch, seq_len, hidden_dim)
    
    Architecture:
    - Two Conv1d blocks with BatchNorm, ReLU, Dropout
    - Processes features along the feature dimension at each timestep
    - Simpler than 2D CNN, less prone to overfitting
    """
    
    def __init__(
        self,
        input_dim: int = 65,
        hidden_dim: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Conv1d Block 1: Process features at each timestep
        self.conv1 = nn.Conv1d(
            in_channels=input_dim,
            out_channels=128,
            kernel_size=3,
            padding=1
        )
        self.bn1 = nn.BatchNorm1d(128)
        self.dropout1 = nn.Dropout(dropout)
        
        # Conv1d Block 2
        self.conv2 = nn.Conv1d(
            in_channels=128,
            out_channels=hidden_dim,
            kernel_size=3,
            padding=1
        )
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.dropout2 = nn.Dropout(dropout)
        
        self.relu = nn.ReLU()
        
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights properly"""
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through 1D CNN.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
        
        Returns:
            Output tensor of shape (batch_size, seq_len, hidden_dim)
        """
        batch_size, seq_len, input_dim = x.shape
        
        # Reshape for 1D convolution: (batch, features, time)
        x = x.permute(0, 2, 1)  # (batch, input_dim, seq_len)
        
        # Conv1d Block 1
        x = self.conv1(x)  # (batch, 128, seq_len)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout1(x)
        
        # Conv1d Block 2
        x = self.conv2(x)  # (batch, hidden_dim, seq_len)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout2(x)
        
        # Reshape back to (batch, seq_len, hidden_dim)
        x = x.permute(0, 2, 1)  # (batch, seq_len, hidden_dim)
        
        return x


class CNN2DFeatureExtractor(nn.Module):
    """
    2D CNN for spatio-temporal feature extraction.
    
    Models both spatial (beacon relationships) and temporal (time) patterns.
    
    Input: (batch, seq_len, num_features) where num_features = 64 (25 RSSI + 39 engineered)
    Output: (batch, seq_len, hidden_dim)
    
    Architecture:
    - Reshape to (batch, seq_len, num_features, 1) for 2D convolution
    - Conv2d kernel (3, 3) captures:
      * Temporal relationships: kernel moves along time dimension (seq_len)
      * Spatial/Feature relationships: kernel moves along feature dimension
    - Two Conv2d blocks with BatchNorm, ReLU, Dropout
    - Reshape back to (batch, seq_len, hidden_dim)
    
    Spatio-Temporal Modeling:
    - Time dimension: Captures temporal patterns (how signals evolve over time)
    - Feature dimension: Captures relationships between beacons and engineered features
    - 2D convolution jointly models both dimensions
    """
    
    def __init__(
        self,
        input_dim: int = 65,
        hidden_dim: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Conv2d Block 1: (65, 1) -> (128, 1)
        self.conv1 = nn.Conv2d(
            in_channels=input_dim,
            out_channels=128,
            kernel_size=(3, 3),
            padding=(1, 1)
        )
        self.bn1 = nn.BatchNorm2d(128)
        self.dropout1 = nn.Dropout2d(dropout)
        
        # Conv2d Block 2: (128, 1) -> (256, 1)
        self.conv2 = nn.Conv2d(
            in_channels=128,
            out_channels=hidden_dim,
            kernel_size=(3, 3),
            padding=(1, 1)
        )
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.dropout2 = nn.Dropout2d(dropout)
        
        self.relu = nn.ReLU()
        
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights properly"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through 2D CNN.
        
        Spatio-Temporal Processing:
        - Reshapes to (batch, seq_len, features, 1) to model:
          * Temporal dimension (seq_len): How signals evolve over time
          * Feature dimension (input_dim): Relationships between beacons and features
        - 2D convolution with kernel (3, 3) captures both temporal and spatial patterns
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
               where input_dim = 64 (25 RSSI beacons + 39 engineered features)
        
        Returns:
            Output tensor of shape (batch_size, seq_len, hidden_dim)
        """
        batch_size, seq_len, input_dim = x.shape
        
        # Reshape for 2D convolution: (batch, channels, height, width)
        # Conv2d expects: (batch, channels, height, width)
        # We treat: channels=input_dim (features), height=seq_len (time), width=1 (spatial)
        # This allows the kernel to capture:
        # - Temporal patterns: along seq_len dimension (height)
        # - Spatial/Feature patterns: along input_dim dimension (channels) - beacon relationships
        x = x.permute(0, 2, 1)  # (batch, input_dim, seq_len) - channels=features, height=time
        x = x.unsqueeze(-1)  # (batch, input_dim, seq_len, 1) - channels=features, height=time, width=1
        
        # Conv2d Block 1: Captures spatio-temporal patterns
        # Kernel (3, 3) processes 3 timesteps × 3 features simultaneously
        # Input: (batch, input_dim, seq_len, 1)
        # Output: (batch, 128, seq_len, 1)
        x = self.conv1(x)  # (batch, 128, seq_len, 1)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout1(x)
        
        # Conv2d Block 2: Deeper spatio-temporal patterns
        # Input: (batch, 128, seq_len, 1)
        # Output: (batch, hidden_dim, seq_len, 1)
        x = self.conv2(x)  # (batch, hidden_dim, seq_len, 1)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout2(x)
        
        # Reshape back to (batch, seq_len, hidden_dim)
        x = x.squeeze(-1)  # (batch, hidden_dim, seq_len)
        x = x.permute(0, 2, 1)  # (batch, seq_len, hidden_dim)
        
        return x
