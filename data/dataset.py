#!/usr/bin/env python3
"""
PyTorch Dataset for MK2
Includes data augmentation for training
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from typing import Optional, Tuple
import random


class MK2Dataset(Dataset):
    """
    PyTorch Dataset for MK2 sequences.
    
    Supports data augmentation:
    - Signal noise (Gaussian)
    - Time shifts (small temporal shifts)
    - Signal dropout (random RSSI zeros)
    - Scaling (small random scaling)
    """
    
    def __init__(
        self,
        sequences: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        noise_std: float = 1.0,
        dropout_prob: float = 0.1,
        scale_range: Tuple[float, float] = (0.95, 1.05)
    ):
        """
        Initialize dataset.
        
        Args:
            sequences: Sequence array (N, seq_len, num_features)
            labels: Label array (N,)
            augment: Whether to apply augmentation (default: False)
            noise_std: Standard deviation for Gaussian noise (default: 1.0)
            dropout_prob: Probability of setting RSSI to 0 (default: 0.1)
            scale_range: Range for random scaling (default: (0.95, 1.05))
        """
        self.sequences = sequences
        self.labels = labels
        self.augment = augment
        self.noise_std = noise_std
        self.dropout_prob = dropout_prob
        self.scale_range = scale_range
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a sample.
        
        Args:
            idx: Sample index
        
        Returns:
            Tuple of (sequence, label)
        """
        sequence = self.sequences[idx].copy()
        label = self.labels[idx]
        
        # Data augmentation (only during training)
        if self.augment:
            sequence = self._augment_sequence(sequence)
        
        # Convert to torch tensors
        sequence = torch.FloatTensor(sequence)
        label = torch.LongTensor([label])[0]
        
        return sequence, label
    
    def _augment_sequence(self, sequence: np.ndarray) -> np.ndarray:
        """
        Apply data augmentation to sequence.
        
        Args:
            sequence: Input sequence (seq_len, num_features)
        
        Returns:
            Augmented sequence
        """
        # 1. Gaussian noise
        if random.random() < 0.5:
            noise = np.random.normal(0, self.noise_std, sequence.shape)
            sequence = sequence + noise
        
        # 2. Signal dropout (for RSSI features, first 25 features)
        if random.random() < 0.3:
            rssi_features = sequence[:, :25] if sequence.shape[1] >= 25 else sequence
            dropout_mask = np.random.random(rssi_features.shape) < self.dropout_prob
            rssi_features[dropout_mask] = 0
            if sequence.shape[1] >= 25:
                sequence[:, :25] = rssi_features
        
        # 3. Random scaling
        if random.random() < 0.5:
            scale = np.random.uniform(self.scale_range[0], self.scale_range[1])
            sequence = sequence * scale
        
        # 4. Small time shift (circular shift)
        if random.random() < 0.3:
            shift = random.randint(-2, 2)
            if shift != 0:
                sequence = np.roll(sequence, shift, axis=0)
        
        return sequence
