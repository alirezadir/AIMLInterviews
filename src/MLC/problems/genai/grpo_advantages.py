"""GRPO group-relative advantages and token-level clipped objective.

Interview prompt: for G sampled completions per prompt, normalize rewards within
each group to get critic-free advantages, then apply a PPO-style clipped
objective per token with a KL penalty to a reference policy.
"""

from __future__ import annotations

import torch


def group_relative_advantages(rewards: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    """rewards [num_prompts, G] -> (r - group mean) / (group std + eps)."""
    if rewards.ndim != 2 or rewards.shape[1] < 2:
        raise ValueError("rewards must be [num_prompts, G] with G >= 2")
    mean = rewards.mean(dim=1, keepdim=True)
    std = rewards.std(dim=1, keepdim=True)  # unbiased; equal rewards -> 0 advantage
    return (rewards - mean) / (std + eps)


def grpo_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    clip_eps: float = 0.2,
    beta: float = 0.04,
) -> torch.Tensor:
    """Token-level GRPO loss.

    Shapes: log probs and mask are [N, T] for N = num_prompts * G completions;
    advantages is [N], one scalar per completion broadcast across its tokens.
    """
    if not (new_logp.shape == old_logp.shape == ref_logp.shape == mask.shape):
        raise ValueError("log-prob tensors and mask must share a shape")
    if advantages.shape != new_logp.shape[:1] or clip_eps <= 0 or beta < 0:
        raise ValueError("advantages must be [N]; clip_eps > 0 and beta >= 0")
    adv = advantages.detach()[:, None]
    ratio = (new_logp - old_logp.detach()).exp()
    surrogate = torch.minimum(ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv)
    # k3 estimator of KL(pi || ref): exp(ref - pi) - (ref - pi) - 1 >= 0.
    delta = ref_logp.detach() - new_logp
    kl = delta.exp() - delta - 1.0
    per_token = -(surrogate - beta * kl)
    mask = mask.to(per_token.dtype)
    # Average over each completion's tokens, then over completions (as in the GRPO paper).
    per_sequence = (per_token * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    return per_sequence.mean()
