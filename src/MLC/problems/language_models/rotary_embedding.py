"""Rotary positional embeddings (RoPE) for batched query/key tensors.

Interview prompt: precompute rotation angles, apply RoPE to [B, H, T, D] queries
and keys, support a position offset for cached decoding, and explain why the
attention score depends only on relative position.
"""

from __future__ import annotations

import torch


def rope_cache(
    max_len: int,
    head_dim: int,
    *,
    base: float = 10000.0,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cos and sin tables of shape [max_len, head_dim]."""
    if max_len < 1 or head_dim < 2 or head_dim % 2:
        raise ValueError("max_len must be positive and head_dim a positive even number")
    inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)  # [D/2]
    angles = torch.outer(torch.arange(max_len, dtype=torch.float32), inv_freq)  # [T, D/2]
    # Rotate-half convention: dim i pairs with dim i + D/2, so duplicate the angles.
    angles = torch.cat([angles, angles], dim=-1)  # [T, D]
    return angles.cos().to(dtype), angles.sin().to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Map [x1, x2] -> [-x2, x1] along the last dimension."""
    first, second = x.chunk(2, dim=-1)
    return torch.cat([-second, first], dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate [B, H, T, D] q and k for positions offset .. offset + T - 1."""
    if q.ndim != 4 or k.ndim != 4 or q.shape[-1] != k.shape[-1] or q.shape[-2] != k.shape[-2]:
        raise ValueError("q and k must be [B, H, T, D] with matching T and D")
    length, dim = q.shape[-2], q.shape[-1]
    if offset < 0 or offset + length > cos.shape[0] or cos.shape[-1] != dim:
        raise ValueError("positions exceed the cache or head_dim mismatches")
    cos_t = cos[offset : offset + length].to(q.dtype)  # [T, D] broadcasts over B, H
    sin_t = sin[offset : offset + length].to(q.dtype)
    return q * cos_t + rotate_half(q) * sin_t, k * cos_t + rotate_half(k) * sin_t
