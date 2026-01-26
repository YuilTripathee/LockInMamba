#!/usr/bin/env python3
"""
Multi-Head Attention and Adaptive Pooling for MK2 Baseline
Residual pooling: attention-weighted + mean pooling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class AdaptiveAttentionPooling(nn.Module):
    """
    Adaptive Pooling with Multi-Head Attention.
    
    Architecture (MTESLA-inspired):
    - Multi-head attention for selective focus
    - Attention-weighted pooling
    - Mean pooling
    - Residual combination: attn_pool + mean_pool
    
    Args:
        input_dim: Input feature dimension
        num_heads: Number of attention heads (default: 8)
        dropout: Dropout rate (default: 0.1)
    """
    
    def __init__(
        self,
        input_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.num_heads = num_heads
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Learnable query for attention pooling
        self.query = nn.Parameter(torch.randn(1, 1, input_dim))
        
        # Layer normalization
        self.norm = nn.LayerNorm(input_dim)
        
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights properly"""
        nn.init.xavier_uniform_(self.query)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through Adaptive Attention Pooling.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
        
        Returns:
            Pooled tensor of shape (batch_size, input_dim)
        """
        batch_size, seq_len, input_dim = x.shape
        
        # Expand query to batch size
        query = self.query.expand(batch_size, -1, -1)  # (batch, 1, input_dim)
        
        # Multi-head attention: query attends to sequence
        attn_out, attn_weights = self.attention(
            query, x, x
        )  # (batch, 1, input_dim)
        
        # Attention-weighted pooling
        attn_pool = attn_out.squeeze(1)  # (batch, input_dim)
        
        # Mean pooling
        mean_pool = x.mean(dim=1)  # (batch, input_dim)
        
        # Residual combination: attn_pool + mean_pool
        pooled = attn_pool + mean_pool
        
        # Normalization
        pooled = self.norm(pooled)
        
        return pooled
