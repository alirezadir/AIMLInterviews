"""PPO clipped surrogate loss for an RLHF minibatch.

Interview prompt: compute the per-token clipped policy objective from new and old
log probabilities and advantages, average over valid response tokens, and report
the clip fraction and approximate KL used to monitor training.
"""

from __future__ import annotations

import torch


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(values.dtype)
    return (values * mask).sum() / mask.sum().clamp(min=1.0)


def ppo_clip_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    *,
    clip_eps: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return (loss, stats); all inputs are [B, T] per-token tensors."""
    if not (new_logp.shape == old_logp.shape == advantages.shape == mask.shape):
        raise ValueError("new_logp, old_logp, advantages, and mask must share a shape")
    if clip_eps <= 0:
        raise ValueError("clip_eps must be positive")
    old_logp, advantages = old_logp.detach(), advantages.detach()
    log_ratio = new_logp - old_logp
    ratio = log_ratio.exp()
    unclipped = ratio * advantages
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages
    # Pessimistic bound: min of the two objectives, negated because we minimize.
    loss = -masked_mean(torch.minimum(unclipped, clipped), mask)
    with torch.no_grad():
        clip_fraction = masked_mean(((ratio - 1.0).abs() > clip_eps).float(), mask)
        # k3 estimator of KL(old || new): (r - 1) - log r, unbiased and non-negative.
        approx_kl = masked_mean((ratio - 1.0) - log_ratio, mask)
    return loss, {"clip_fraction": float(clip_fraction), "approx_kl": float(approx_kl)}
