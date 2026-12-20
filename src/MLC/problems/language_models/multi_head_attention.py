"""Multi-head self-attention as a PyTorch module.

Interview prompt: implement multi-head attention with Q/K/V projections, head
splitting, optional causal and key-padding masks, and an output projection while
preserving every batch, head, and sequence dimension.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class MultiHeadAttention(nn.Module):
    """Self-attention over [B, T, d_model] inputs with a fused QKV projection."""

    def __init__(self, d_model: int, n_heads: int, *, bias: bool = True) -> None:
        super().__init__()
        if d_model < 1 or n_heads < 1 or d_model % n_heads:
            raise ValueError("d_model must be a positive multiple of n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.out = nn.Linear(d_model, d_model, bias=bias)

    def forward(
        self,
        x: torch.Tensor,
        *,
        causal: bool = False,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Attend; `key_padding_mask` is [B, T] with True marking valid keys."""
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError("x must have shape [B, T, d_model]")
        batch, length, _ = x.shape
        # [B, T, 3D] -> 3 x [B, H, T, Dh]
        q, k, v = self.qkv(x).split(self.d_model, dim=-1)
        q, k, v = (t.view(batch, length, self.n_heads, self.head_dim).transpose(1, 2) for t in (q, k, v))

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)  # [B, H, T, T]
        allowed = build_attention_mask(batch, length, causal, key_padding_mask, x.device)
        if allowed is not None:
            scores = scores.masked_fill(~allowed, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        context = weights @ v  # [B, H, T, Dh]
        return self.out(context.transpose(1, 2).reshape(batch, length, self.d_model))


def build_attention_mask(
    batch: int,
    length: int,
    causal: bool,
    key_padding_mask: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor | None:
    """Return a boolean [B, 1, T, T] mask (True = may attend), or None."""
    allowed = None
    if causal:
        allowed = torch.ones(length, length, dtype=torch.bool, device=device).tril()
        allowed = allowed.expand(batch, 1, length, length)
    if key_padding_mask is not None:
        if key_padding_mask.shape != (batch, length):
            raise ValueError("key_padding_mask must have shape [B, T]")
        keys = key_padding_mask.to(torch.bool)[:, None, None, :]
        allowed = keys if allowed is None else allowed & keys
    if allowed is not None and not allowed.any(dim=-1).all():
        raise ValueError("every query must be allowed to attend to at least one key")
    return allowed
