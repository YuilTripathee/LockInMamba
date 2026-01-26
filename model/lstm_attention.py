#!/usr/bin/env python3
"""
Bi-Attention LSTM for MK2 Baseline
Bidirectional LSTM with self-attention mechanism
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class BiAttentionLSTM(nn.Module):
    """
    Bidirectional LSTM with Self-Attention.
    
    Architecture:
    - Bidirectional LSTM (2 layers)
    - Self-attention on LSTM outputs
    - Residual connection
    
    Args:
        input_dim: Input feature dimension
        hidden_dim: LSTM hidden dimension
        num_layers: Number of LSTM layers (default: 2)
        dropout: Dropout rate (default: 0.1)
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Bidirectional LSTM
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Output dimension is 2 * hidden_dim (bidirectional)
        lstm_bidirectional_dim = hidden_dim * 2
        
        # Projection to compress bidirectional output to hidden_dim
        # This maintains bidirectional information but keeps dimensions consistent
        self.projection = nn.Linear(lstm_bidirectional_dim, hidden_dim)
        
        # Self-attention on LSTM outputs (after projection)
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,  # Use hidden_dim instead of 2*hidden_dim
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        self.norm = nn.LayerNorm(hidden_dim)
        
        # Output dimension is now hidden_dim (not 2*hidden_dim)
        self.lstm_output_dim = hidden_dim
        
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights properly"""
        for module in self.modules():
            if isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through Bi-Attention LSTM.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
        
        Returns:
            Output tensor of shape (batch_size, seq_len, lstm_output_dim)
        """
        # LSTM forward pass
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, 2 * hidden_dim)
        
        # Project bidirectional output to hidden_dim
        lstm_projected = self.projection(lstm_out)  # (batch, seq_len, hidden_dim)
        
        # Self-attention on LSTM outputs (after projection)
        attn_out, attn_weights = self.attention(
            lstm_projected, lstm_projected, lstm_projected
        )  # (batch, seq_len, hidden_dim)
        
        # Residual connection and normalization
        output = self.norm(attn_out + lstm_projected)
        
        return output
