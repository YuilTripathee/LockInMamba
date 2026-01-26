#!/usr/bin/env python3
"""
Bi-directional Attention GRU for MK2 Baseline
GRU with attention mechanism for temporal modeling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class BiAttentionGRU(nn.Module):
    """
    Bi-directional GRU with Attention Mechanism.
    
    Architecture:
    1. Bi-directional GRU (2 layers)
    2. Multi-head attention over GRU outputs
    3. Residual connection
    
    GRU vs LSTM:
    - GRU has fewer parameters (2 gates vs 3 gates)
    - GRU often generalizes better (less overfitting)
    - GRU is faster to train
    - For this task, GRU should work well
    
    Args:
        input_dim: Input feature dimension
        hidden_dim: GRU hidden dimension
        num_layers: Number of GRU layers (default: 2)
        dropout: Dropout rate (default: 0.1)
        num_heads: Number of attention heads (default: 4)
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        num_heads: int = 4
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        
        # Bi-directional GRU
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # GRU output dimension (bidirectional = 2 * hidden_dim)
        gru_output_dim = 2 * hidden_dim
        
        # Multi-head attention over GRU outputs (no projection - keep 256-dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=gru_output_dim,  # Use 2*hidden_dim (256 for hidden_dim=128)
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        self.norm = nn.LayerNorm(gru_output_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Output dimension is 2*hidden_dim (bidirectional, no projection)
        self.output_dim = gru_output_dim
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            
        Returns:
            Output tensor of shape (batch_size, seq_len, hidden_dim)
        """
        # Bi-directional GRU
        gru_out, _ = self.gru(x)  # (batch_size, seq_len, 2 * hidden_dim)
        
        # Multi-head attention (no projection - keep 256-dim)
        attn_out, _ = self.attention(gru_out, gru_out, gru_out)
        
        # Residual connection + normalization
        out = self.norm(gru_out + attn_out)
        out = self.dropout(out)
        
        return out
    
    def get_output_dim(self) -> int:
        """Get output dimension"""
        return self.output_dim
