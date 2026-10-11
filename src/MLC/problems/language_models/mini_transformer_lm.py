"""A tiny decoder-only transformer language model.

Interview prompt: wire token embeddings, pre-norm blocks (RMSNorm, causal
multi-head attention, SwiGLU MLP), a final norm, and a tied output head; return
logits and an optional shifted next-token loss that respects ignore_index.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from problems.language_models.multi_head_attention import MultiHeadAttention
from problems.language_models.rms_norm import RMSNorm


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, hidden: int) -> None:
        super().__init__()
        self.attn_norm, self.mlp_norm = RMSNorm(d_model), RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, bias=False)
        self.mlp = SwiGLU(d_model, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), causal=True)  # pre-norm residual
        return x + self.mlp(self.mlp_norm(x))


class MiniTransformerLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, n_layers: int, max_len: int) -> None:
        super().__init__()
        if min(vocab_size, d_model, n_heads, n_layers, max_len) < 1:
            raise ValueError("all sizes must be positive")
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)  # learned positions keep the answer short
        self.blocks = nn.ModuleList(Block(d_model, n_heads, 4 * d_model) for _ in range(n_layers))
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying
        self.apply(self._init)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)  # small init -> near-uniform logits
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """input_ids [B, T] -> logits [B, T, V]; targets are aligned with inputs and shifted here."""
        if input_ids.ndim != 2 or input_ids.shape[1] > self.max_len:
            raise ValueError("input_ids must be [B, T] with T <= max_len")
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(positions)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.norm(x))
        if targets is None:
            return logits, None
        # Position t predicts token t + 1.
        shifted_logits = logits[:, :-1].reshape(-1, logits.shape[-1])
        loss = F.cross_entropy(shifted_logits, targets[:, 1:].reshape(-1), ignore_index=ignore_index)
        return logits, loss
