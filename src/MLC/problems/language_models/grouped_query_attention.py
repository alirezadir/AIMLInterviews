"""Grouped-query attention with shared key/value heads.

Interview prompt: implement attention where several query heads share one K/V
head, show that it generalizes MHA (n_kv_heads == n_heads) and MQA
(n_kv_heads == 1), and estimate the KV-cache memory it saves.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class GroupedQueryAttention(nn.Module):
    """Causal self-attention with n_heads query heads and n_kv_heads K/V heads."""

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int) -> None:
        super().__init__()
        if d_model < 1 or n_heads < 1 or d_model % n_heads:
            raise ValueError("d_model must be a positive multiple of n_heads")
        if n_kv_heads < 1 or n_heads % n_kv_heads:
            raise ValueError("n_kv_heads must divide n_heads")
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        # The savings: K/V projections (and the KV cache) shrink by n_heads / n_kv_heads.
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, *, causal: bool = True) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("x must have shape [B, T, d_model]")
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        # [B, Hkv, T, Dh] -> [B, H, T, Dh]: kv head j serves query heads j*g .. j*g+g-1.
        group = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        if causal:
            future = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
            scores = scores.masked_fill(future, float("-inf"))
        context = torch.softmax(scores, dim=-1) @ v
        return self.o_proj(context.transpose(1, 2).reshape(batch, length, -1))


def kv_cache_bytes(
    *,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int = 1,
    bytes_per_element: int = 2,
) -> int:
    """Bytes to cache K and V: 2 * layers * batch * seq * kv_heads * head_dim * dtype."""
    values = (n_layers, n_kv_heads, head_dim, seq_len, batch_size, bytes_per_element)
    if any(value < 1 for value in values):
        raise ValueError("all sizes must be positive")
    return 2 * n_layers * batch_size * seq_len * n_kv_heads * head_dim * bytes_per_element
