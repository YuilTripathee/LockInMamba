#!/usr/bin/env python3
"""
MK5 Ablation Models
Toggle-based architecture variants for ablation studies
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict

# Use absolute imports to avoid relative import issues
import sys
import os
model_dir = os.path.dirname(os.path.abspath(__file__))
if model_dir not in sys.path:
    sys.path.insert(0, model_dir)

from cnn_feature_extractor import CNN1DFeatureExtractor, CNN2DFeatureExtractor
from mamba2_blocks import SimpleMambaBlock
from gru_attention import BiAttentionGRU
from attention_pooling import AdaptiveAttentionPooling


class MK5Ablation(nn.Module):
    """
    MK5 Ablation Model with toggle switches for components.
    
    Architecture variants:
    1. Baseline_1D: 1D CNN → Adaptive Pooling → Classification
    2. Baseline_2D: 2D CNN → Adaptive Pooling → Classification
    3. Ablation_1: 2D CNN → Mamba2 → Adaptive Pooling → Classification
    4. Ablation_2: 2D CNN → Mamba2 → GRU + Attention → Adaptive Pooling → Classification
    
    Args:
        input_dim: Input feature dimension
        hidden_dim: Hidden dimension
        num_classes: Number of location classes
        state_dim: Mamba2 state dimension (if use_mamba=True)
        mamba_expand: Mamba2 expansion factor (if use_mamba=True)
        dropout: Dropout rate
        mamba_layers: Number of Mamba2 layers (if use_mamba=True)
        gru_layers: Number of GRU layers (if use_gru=True)
        attention_heads: Number of attention heads
        cnn_type: '1d' or '2d' (default: '1d')
        use_mamba: Whether to use Mamba2 blocks (default: False for baseline)
        use_gru: Whether to use GRU + Attention (default: False for baseline)
    """
    
    def __init__(
        self,
        input_dim: int = 64,
        hidden_dim: int = 64,
        num_classes: int = 21,
        state_dim: int = 16,
        mamba_expand: float = 2,
        dropout: float = 0.15,
        mamba_layers: int = 2,
        gru_layers: int = 1,
        attention_heads: int = 4,
        cnn_type: str = '1d',  # '1d' or '2d'
        use_mamba: bool = False,
        use_gru: bool = False
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.cnn_type = cnn_type
        self.use_mamba = use_mamba
        self.use_gru = use_gru
        
        # 1. CNN Feature Extraction (1D or 2D)
        if cnn_type == '1d':
            self.cnn_extractor = CNN1DFeatureExtractor(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                dropout=dropout
            )
        elif cnn_type == '2d':
            self.cnn_extractor = CNN2DFeatureExtractor(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                dropout=dropout
            )
        else:
            raise ValueError(f"Unknown CNN type: {cnn_type}. Use '1d' or '2d'")
        self.norm_cnn = nn.LayerNorm(hidden_dim)
        
        # 2. Mamba2 Blocks (optional, controlled by use_mamba)
        self.mamba_blocks = None
        if use_mamba:
            self.mamba_blocks = nn.ModuleList()
            for i in range(mamba_layers):
                self.mamba_blocks.append(
                    SimpleMambaBlock(
                        input_dim=hidden_dim,
                        hidden_dim=hidden_dim,
                        state_dim=state_dim,
                        expand=mamba_expand
                    )
                )
            self.norm_mamba = nn.LayerNorm(hidden_dim)
        
        # 3. Bi-Attention GRU (optional, controlled by use_gru)
        self.bi_att_gru = None
        if use_gru:
            self.bi_att_gru = BiAttentionGRU(
                input_dim=hidden_dim,
                hidden_dim=hidden_dim,
                num_layers=gru_layers,
                dropout=dropout,
                num_heads=attention_heads
            )
            # GRU output is bidirectional, so dimension doubles
            gru_output_dim = hidden_dim * 2
            self.norm_gru = nn.LayerNorm(gru_output_dim)
        else:
            gru_output_dim = hidden_dim
        
        # 4. Adaptive Attention Pooling (always used)
        self.adaptive_pooling = AdaptiveAttentionPooling(
            input_dim=gru_output_dim,
            num_heads=attention_heads,
            dropout=dropout
        )
        
        # 5. Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(gru_output_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: (batch, seq_len, input_dim)
        
        Returns:
            logits: (batch, num_classes)
        """
        # 1. CNN Feature Extraction
        x = self.cnn_extractor(x)  # (batch, seq_len, hidden_dim)
        x = self.norm_cnn(x)
        
        # 2. Mamba2 Blocks (if enabled)
        if self.use_mamba and self.mamba_blocks is not None:
            for mamba_block in self.mamba_blocks:
                x = mamba_block(x)  # (batch, seq_len, hidden_dim)
            x = self.norm_mamba(x)
        
        # 3. Bi-Attention GRU (if enabled)
        if self.use_gru and self.bi_att_gru is not None:
            x = self.bi_att_gru(x)  # (batch, seq_len, hidden_dim * 2)
            x = self.norm_gru(x)
        
        # 4. Adaptive Pooling
        x = self.adaptive_pooling(x)  # (batch, gru_output_dim)
        
        # 5. Classification
        logits = self.classifier(x)  # (batch, num_classes)
        
        return logits
    
    def get_model_info(self) -> Dict:
        """Get model information"""
        num_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        cnn_str = "1D CNN" if self.cnn_type == '1d' else "2D CNN"
        architecture = cnn_str
        if self.use_mamba:
            architecture += " → Mamba2"
        if self.use_gru:
            architecture += " → GRU+Att"
        architecture += " → Pooling → Classification"
        
        return {
            'architecture': architecture,
            'total_parameters': num_params,
            'cnn_type': self.cnn_type,
            'use_mamba': self.use_mamba,
            'use_gru': self.use_gru,
            'hidden_dim': self.hidden_dim,
            'num_classes': self.num_classes
        }
