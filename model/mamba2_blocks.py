#!/usr/bin/env python3
"""
Mamba2 Blocks for Temporal Sequence Modeling (MTESLA-style)
Simple Mamba2 implementation that preserves natural temporal order
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import warnings

# Import Mamba2 with fallbacks (following MTESLA pattern)
HAS_MAMBA2 = False
HAS_MAMBA_SSM = False
Mamba2 = None
Mamba = None

try:
    import mamba_ssm.modules.mamba2 as mamba2_module
    from mamba_ssm.modules.mamba2 import Mamba2 as _Mamba2Base
    
    # Fix factory_kwargs issue (from MTESLA)
    _original_init = _Mamba2Base.__init__
    def _fixed_init(self, *args, device=None, dtype=None, **kwargs):
        if device is None and dtype is None:
            import torch
            if not hasattr(torch, '_mamba2_patched'):
                def _make_patcher(orig_func):
                    def _patched(*args, **kwargs):
                        filtered = {k: v for k, v in kwargs.items() if v is not None}
                        if args:
                            if isinstance(args[0], (tuple, list)):
                                size = tuple(int(x) for x in args[0])
                                return orig_func(size, *args[1:], **filtered)
                            elif isinstance(args[0], (int, float)):
                                return orig_func(int(args[0]), *args[1:], **filtered)
                        return orig_func(*args, **filtered)
                    return _patched
                
                torch.empty = _make_patcher(torch.empty)
                torch.rand = _make_patcher(torch.rand)
                torch.ones = _make_patcher(torch.ones)
                torch._mamba2_patched = True
            return _original_init(self, *args, device=None, dtype=None, **kwargs)
        else:
            return _original_init(self, *args, device=device, dtype=dtype, **kwargs)
    
    _Mamba2Base.__init__ = _fixed_init
    Mamba2 = _Mamba2Base
    HAS_MAMBA2 = True
    HAS_MAMBA_SSM = True
except Exception as e:
    HAS_MAMBA2 = False
    _mamba2_import_error = e
    # Try Mamba v1 as fallback
    try:
        from mamba_ssm.modules.mamba_simple import Mamba
        HAS_MAMBA_SSM = True
        Mamba = Mamba
    except ImportError:
        try:
            from mamba_ssm import Mamba
            HAS_MAMBA_SSM = True
            Mamba = Mamba
        except ImportError:
            HAS_MAMBA_SSM = False
            Mamba = None


class PyTorchMamba(nn.Module):
    """
    PyTorch-native Mamba fallback (simplified version)
    """
    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        d_inner = int(expand * d_model)
        
        self.in_proj = nn.Linear(d_model, d_inner * 2)
        self.conv1d = nn.Conv1d(
            in_channels=d_inner,
            out_channels=d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=d_inner
        )
        self.x_proj = nn.Linear(d_inner, d_state * 2)
        self.dt_proj = nn.Linear(d_inner, d_state)
        self.out_proj = nn.Linear(d_inner, d_model)
        self.activation = "silu"
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        
        x = x.transpose(1, 2)
        x = self.conv1d(x)[:, :, :L]
        x = x.transpose(1, 2)
        
        x = F.silu(x)
        x = x * z
        x = self.out_proj(x)
        
        return x


class SimpleMambaBlock(nn.Module):
    """
    Simple Mamba2 Block for Temporal Sequences
    
    Preserves natural temporal order - no prioritization or permutation.
    Designed for time series data (BLE RSSI sequences) where temporal
    relationships are critical.
    
    Based on MTESLA's proven approach for temporal sequence modeling.
    
    Args:
        input_dim: Input feature dimension
        hidden_dim: Hidden dimension for Mamba2
        state_dim: State dimension for Mamba2 (default: 16)
        d_conv: Convolution dimension (default: 4)
        expand: Expansion factor (default: 1.5)
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        state_dim: int = 16,
        d_conv: int = 4,
        expand: float = 1.5
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.state_dim = state_dim
        
        # Input projection if dimensions don't match
        if input_dim != hidden_dim:
            self.input_proj = nn.Linear(input_dim, hidden_dim)
        else:
            self.input_proj = None
        
        # Mamba2 with fallbacks
        if HAS_MAMBA2 and Mamba2 is not None:
            self.mamba = Mamba2(
                d_model=hidden_dim,
                d_state=state_dim,
                d_conv=d_conv,
                expand=expand
            )
            self._mamba_impl = "Mamba2"
        elif HAS_MAMBA_SSM and Mamba is not None:
            self.mamba = Mamba(
                d_model=hidden_dim,
                d_state=state_dim,
                d_conv=d_conv,
                expand=expand
            )
            self._mamba_impl = "Mamba_v1"
        else:
            warnings.warn(
                f"⚠️  Mamba2 and Mamba v1 not available! Using PyTorchMamba fallback. "
                f"HAS_MAMBA2={HAS_MAMBA2}, HAS_MAMBA_SSM={HAS_MAMBA_SSM}",
                UserWarning
            )
            self.mamba = PyTorchMamba(
                d_model=hidden_dim,
                d_state=state_dim,
                d_conv=d_conv,
                expand=int(expand)
            )
            self._mamba_impl = "PyTorchMamba"
        
        # Output projection back to input_dim if needed
        if hidden_dim != input_dim:
            self.output_proj = nn.Linear(hidden_dim, input_dim)
        else:
            self.output_proj = None
        
        # Layer normalization
        self.norm = nn.LayerNorm(input_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through Simple Mamba2 Block.
        
        Preserves natural temporal order - processes sequence as-is.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
        
        Returns:
            Output tensor of shape (batch_size, seq_len, input_dim)
        """
        # Save original input for residual connection
        residual = x  # (batch_size, seq_len, input_dim)
        
        # Project to hidden_dim if needed
        if self.input_proj is not None:
            x = self.input_proj(x)  # (batch_size, seq_len, hidden_dim)
        
        # Ensure tensor is contiguous for Mamba2 (fixes stride error)
        # Mamba2's causal_conv1d requires contiguous tensors with stride(1) == 1
        if not x.is_contiguous():
            x = x.contiguous()
        
        # Ensure Mamba2 and input are on the same device (CUDA)
        mamba_device = next(self.mamba.parameters()).device
        if x.device != mamba_device:
            x = x.to(mamba_device)
        
        # Mamba2 forward pass (preserves temporal order)
        mamba_output = self.mamba(x)
        
        # Ensure output is contiguous
        if not mamba_output.is_contiguous():
            mamba_output = mamba_output.contiguous()
        
        # Project back to input_dim if needed
        if self.output_proj is not None:
            mamba_output = self.output_proj(mamba_output)
        
        # Residual connection and normalization
        output = self.norm(mamba_output + residual)
        
        return output
