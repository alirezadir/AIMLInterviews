"""Root-mean-square layer normalization.

Interview prompt: implement RMSNorm, explain how it differs from LayerNorm (no
mean subtraction, no bias), and keep it numerically safe under mixed precision.
"""

from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * weight over the last dimension."""

    def __init__(self, dim: int, *, eps: float = 1e-6) -> None:
        super().__init__()
        if dim < 1 or eps <= 0:
            raise ValueError("dim must be positive and eps positive")
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.weight.shape[0]:
            raise ValueError("last dimension must equal the normalized dim")
        # Squares of bf16/fp16 values overflow or lose precision; reduce in fp32.
        x32 = x.float()
        normed = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)
