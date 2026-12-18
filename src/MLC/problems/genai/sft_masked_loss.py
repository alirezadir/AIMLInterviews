"""Supervised fine-tuning loss restricted to response tokens.

Interview prompt: build labels for a padded prompt+response batch so that prompt
and padding tokens are ignored, then compute next-token cross-entropy averaged
over response tokens only.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

IGNORE_INDEX = -100


def build_sft_labels(
    input_ids: torch.Tensor,
    prompt_lengths: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Copy input_ids and set prompt positions and padding to IGNORE_INDEX.

    Assumes right padding: row b is prompt[:prompt_lengths[b]] + response + pads.
    """
    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError("input_ids and attention_mask must both be [B, T]")
    if prompt_lengths.shape != (input_ids.shape[0],) or (prompt_lengths < 0).any():
        raise ValueError("prompt_lengths must be a non-negative [B] tensor")
    positions = torch.arange(input_ids.shape[1], device=input_ids.device)[None, :]
    is_prompt = positions < prompt_lengths[:, None]
    labels = input_ids.clone()
    labels[is_prompt | ~attention_mask.bool()] = IGNORE_INDEX
    return labels


def sft_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy over response tokens; logits [B, T, V], labels [B, T]."""
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("logits must be [B, T, V] and labels [B, T]")
    # Logit at position t predicts label at t + 1.
    shifted_logits = logits[:, :-1].reshape(-1, logits.shape[-1])
    shifted_labels = labels[:, 1:].reshape(-1)
    if (shifted_labels == IGNORE_INDEX).all():
        raise ValueError("batch has no response tokens to train on")
    # Token-level mean: long responses weigh more than short ones (vs per-sequence mean).
    return F.cross_entropy(shifted_logits, shifted_labels, ignore_index=IGNORE_INDEX)
