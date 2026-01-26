#!/usr/bin/env python3
"""
MK2 Baseline Model (Phase 1)
Deep Learning Spatio-Temporal Model for Indoor Localization

    Architecture:
    2D CNN → Mamba2 (temporal) → Bi-Att-GRU → Multi-Head Attention →
Adaptive Pooling → Classification Head
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict

from .cnn_feature_extractor import CNN1DFeatureExtractor, CNN2DFeatureExtractor
from .mamba2_blocks import SimpleMambaBlock
from .gru_attention import BiAttentionGRU  # Changed to GRU (fewer parameters, better generalization)
from .attention_pooling import AdaptiveAttentionPooling


class MK2Baseline(nn.Module):
    """
    MK2 Baseline Model for Indoor Localization.
    
    Phase 1 Architecture:
    1. 2D CNN Feature Extraction
    2. Mamba2 Blocks (2 layers, temporal) - Process CNN outputs for long-range deps (preserves temporal order)
    3. Bi-Attention GRU (2 layers) - Process Mamba2 outputs (fewer parameters than LSTM)
    4. Multi-Head Attention
    5. Adaptive Pooling (Residual: attention + mean)
    6. Classification Head
    
    Args:
        input_dim: Input feature dimension (default: 65)
        hidden_dim: Hidden dimension (default: 256)
        num_classes: Number of location classes (default: 21)
        state_dim: Mamba2 state dimension (default: 16)
        mamba_expand: Mamba2 expansion factor (default: 1.5)
        dropout: Dropout rate (default: 0.1)
    """
    
    def __init__(
        self,
        input_dim: int = 65,
        hidden_dim: int = 256,
        num_classes: int = 21,
        state_dim: int = 16,
        mamba_expand: float = 2,  # Integer required for Mamba2 dimension compatibility
        dropout: float = 0.1,
        mamba_layers: int = 2,
        cnn_type: str = '1d',  # '1d' or '2d'
        gru_layers: int = 2,  # Number of GRU layers (default: 2)
        attention_heads: int = 4  # Number of attention heads (default: 4)
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.mamba_layers = mamba_layers
        self.cnn_type = cnn_type
        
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
        
        # LayerNorm after CNN
        self.norm_cnn = nn.LayerNorm(hidden_dim)
        
        # 2. Mamba2 Blocks (configurable layers, temporal)
        # Process CNN outputs for long-range dependencies (preserves temporal order)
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
        
        # LayerNorm after Mamba blocks
        self.norm_mamba = nn.LayerNorm(hidden_dim)
        
        # 3. Bi-Attention GRU (configurable layers) - Changed from LSTM (fewer parameters, better generalization)
        self.bi_att_gru = BiAttentionGRU(
            input_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=gru_layers,
            dropout=dropout,
            num_heads=attention_heads
        )
        gru_output_dim = self.bi_att_gru.get_output_dim()
        
        # LayerNorm after GRU
        self.norm_gru = nn.LayerNorm(gru_output_dim)
        
        # 4. Multi-Head Attention + Adaptive Pooling (configurable heads)
        self.adaptive_pooling = AdaptiveAttentionPooling(
            input_dim=gru_output_dim,  # GRU output dimension
            num_heads=attention_heads,  # Configurable number of heads
            dropout=dropout
        )
        
        # 5. Classification Head (simplified: removed middle layer)
        self.classifier = nn.Sequential(
            nn.Linear(gru_output_dim, 128),  # GRU output → 128
            nn.Dropout(dropout * 2),  # Higher dropout for classifier
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
        
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights properly"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through MK2 Baseline Model.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
        
        Returns:
            Logits tensor of shape (batch_size, num_classes)
        """
        # Ensure contiguous
        if not x.is_contiguous():
            x = x.contiguous()
        
        # 1. CNN Feature Extraction
        x = self.cnn_extractor(x)  # (batch, seq_len, hidden_dim)
        x = self.norm_cnn(x)  # LayerNorm after CNN
        if not x.is_contiguous():
            x = x.contiguous()
        
        # 2. Mamba2 Blocks (process CNN outputs for long-range dependencies)
        for mamba_block in self.mamba_blocks:
            x = mamba_block(x)  # (batch, seq_len, hidden_dim)
            if not x.is_contiguous():
                x = x.contiguous()
        x = self.norm_mamba(x)  # LayerNorm after Mamba blocks
        if not x.is_contiguous():
            x = x.contiguous()
        
        # 3. Bi-Attention GRU (process Mamba2 outputs)
        x = self.bi_att_gru(x)  # (batch, seq_len, gru_output_dim)
        x = self.norm_gru(x)  # LayerNorm after GRU
        if not x.is_contiguous():
            x = x.contiguous()
        
        # 4. Adaptive Pooling
        x = self.adaptive_pooling(x)  # (batch, gru_output_dim)
        
        # 5. Classification Head
        logits = self.classifier(x)  # (batch, num_classes)
        
        return logits
    
    def count_parameters(self) -> int:
        """Count total number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_info(self) -> Dict:
        """Get model architecture information"""
        return {
            'input_dim': self.input_dim,
            'hidden_dim': self.hidden_dim,
            'num_classes': self.num_classes,
            'total_parameters': self.count_parameters(),
            'architecture': 'MK2 Baseline (Phase 1)',
            'mamba_layers': self.mamba_layers,
            'cnn_type': self.cnn_type,
            'components': [
                f'{self.cnn_type.upper()} CNN Feature Extractor',
                f'Mamba2 Blocks ({self.mamba_layers} layer(s), temporal)',
                'Bi-Attention GRU (2 layers)',
                'Multi-Head Attention + Adaptive Pooling',
                'Classification Head'
            ]
        }
