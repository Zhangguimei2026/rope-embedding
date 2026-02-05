"""
Basic Rotary Positional Embeddings (RoPE) implementation.
Supports PyTorch tensors and NumPy arrays. Provides helpers to build sin/cos
cache and to apply rotary embeddings to a tensor whose last dimension is the
rotary dimension (head_dim).

Functions:
- build_sin_cos (torch/numpy): returns sin, cos arrays of shape (seq_len, head_dim)
- apply_rope (torch/numpy): apply rotary embeddings to a tensor

This is intentionally small and dependency-light for easy integration.
"""
from typing import Tuple

try:
    import torch
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False

import math
import numpy as np

def _make_inv_freq(head_dim: int, base: int = 10000) -> np.ndarray:
    """Inverse frequency for RoPE angles (numpy)."""
    return 1.0 / (base ** (np.arange(0, head_dim, 2) / head_dim))

def build_sin_cos_numpy(seq_len: int, head_dim: int, base: int = 10000) -> Tuple[np.ndarray, np.ndarray]:
    """Build sin and cos arrays for RoPE (numpy).

    Returns:
        sin, cos each of shape (seq_len, head_dim)
    """
    inv_freq = _make_inv_freq(head_dim, base)
    positions = np.arange(seq_len)[:, None]
    angles = positions * inv_freq[None, :]
    sin = np.sin(angles)
    cos = np.cos(angles)
    # Interleave to match even/odd dim layout: [sin0, sin0, sin1, sin1, ...]
    sin = np.repeat(sin, 2, axis=1)
    cos = np.repeat(cos, 2, axis=1)
    return sin, cos

if _HAS_TORCH:
    def build_sin_cos_torch(seq_len: int, head_dim: int, device=None, dtype=None, base: int = 10000):
        """Build sin and cos tensors for RoPE (torch)."""
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=dtype) / head_dim))
        positions = torch.arange(seq_len, device=device, dtype=dtype)[:, None]
        angles = positions * inv_freq[None, :]
        sin = torch.sin(angles)
        cos = torch.cos(angles)
        sin = sin.repeat_interleave(2, dim=-1)
        cos = cos.repeat_interleave(2, dim=-1)
        return sin, cos

def _rotate_half_numpy(x: np.ndarray) -> np.ndarray:
    """Rotate pairs for RoPE (numpy)."""
    x = x.reshape(*x.shape[:-1], -1, 2)
    x1 = x[..., 0]
    x2 = x[..., 1]
    res = np.stack((-x2, x1), axis=-1)
    return res.reshape(*x.shape[:-2], -1)


def apply_rope_numpy(x: np.ndarray, sin: np.ndarray, cos: np.ndarray, seq_dim: int = -2) -> np.ndarray:
    """Apply RoPE to a numpy array.

    Args:
        x: array with shape (..., seq_len, head_dim) or (..., head_dim) if seq_dim refers to last axis.
        sin, cos: arrays of shape (seq_len, head_dim)
        seq_dim: which axis corresponds to sequence length (default -2)
    Returns:
        rotated array same shape as x
    """
    # Move sequence dim to axis -2 to align with sin/cos shape
    x_nd = np.moveaxis(x, seq_dim, -2)
    seq_len = x_nd.shape[-2]
    assert sin.shape[0] >= seq_len, "sin cache too small"
    sin_ = sin[:seq_len]
    cos_ = cos[:seq_len]
    # broadcast sin/cos to x shape
    while sin_.ndim < x_nd.ndim:
        sin_ = sin_[None, ...]
        cos_ = cos_[None, ...]
    # apply
    x_even = x_nd[..., 0::2]
    x_odd = x_nd[..., 1::2]
    x_rotated = np.empty_like(x_nd)
    x_rotated[..., 0::2] = x_even * cos_ - x_odd * sin_
    x_rotated[..., 1::2] = x_even * sin_ + x_odd * cos_
    return np.moveaxis(x_rotated, -2, seq_dim)

if _HAS_TORCH:
    def _rotate_half_torch(x: "torch.Tensor") -> "torch.Tensor":
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    
def apply_rope_torch(x: "torch.Tensor", sin: "torch.Tensor", cos: "torch.Tensor", seq_dim: int = -2) -> "torch.Tensor":
        """Apply RoPE to a torch tensor.

        x shape: (..., seq_len, head_dim)
        sin/cos shape: (seq_len, head_dim)
        """
        # Move seq dim to -2
        x_t = x.transpose(seq_dim, -2) if seq_dim != -2 else x
        seq_len = x_t.shape[-2]
        sin_ = sin[:seq_len]
        cos_ = cos[:seq_len]
        # expand dims to match x_t
        while sin_.ndim < x_t.ndim:
            sin_ = sin_[None, ...]
            cos_ = cos_[None, ...]
        x_even = x_t[..., 0::2]
        x_odd = x_t[..., 1::2]
        x_rot = x_t.clone()
        x_rot[..., 0::2] = x_even * cos_ - x_odd * sin_
        x_rot[..., 1::2] = x_even * sin_ + x_odd * cos_
        return x_rot.transpose(seq_dim, -2) if seq_dim != -2 else x_rot


# Public API
__all__ = [
    "build_sin_cos_numpy",
    "apply_rope_numpy",
] 
if _HAS_TORCH:
    __all__ += ["build_sin_cos_torch", "apply_rope_torch"]
