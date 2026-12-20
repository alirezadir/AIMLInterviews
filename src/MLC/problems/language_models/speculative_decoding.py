"""Speculative decoding verification step with the exact acceptance rule.

Interview prompt: given k draft tokens with draft probabilities q and the target
model's probabilities p at the same positions, accept or reject them so that the
emitted tokens are distributed exactly as if sampled from the target model.
"""

from __future__ import annotations

import torch


def speculative_verify(
    draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> list[int]:
    """Return the tokens emitted this step (between 1 and k + 1 tokens).

    Shapes: draft_tokens [k]; draft_probs [k, V] (q_i over the vocab);
    target_probs [k + 1, V] (p_i, with the extra row used for the bonus token).
    """
    k = draft_tokens.shape[0]
    if draft_tokens.ndim != 1 or draft_probs.shape[0] != k or target_probs.shape[0] != k + 1:
        raise ValueError("expected draft_tokens [k], draft_probs [k, V], target_probs [k+1, V]")
    if draft_probs.shape[1] != target_probs.shape[1]:
        raise ValueError("draft and target vocabularies must match")

    emitted: list[int] = []
    for i in range(k):
        token = int(draft_tokens[i])
        p, q = target_probs[i, token], draft_probs[i, token]
        # Accept with probability min(1, p/q); q > 0 because the draft sampled this token.
        u = torch.rand((), generator=generator)
        if u < torch.clamp(p / q, max=1.0):
            emitted.append(token)
            continue
        # Rejected: resample from the residual norm(max(0, p - q)), which corrects the bias.
        residual = torch.clamp(target_probs[i] - draft_probs[i], min=0.0)
        if residual.sum() <= 0:  # only possible numerically when p == q
            residual = target_probs[i]
        emitted.append(int(torch.multinomial(residual / residual.sum(), 1, generator=generator)))
        return emitted

    # Every draft accepted: the target's next-position distribution gives a free token.
    emitted.append(int(torch.multinomial(target_probs[k], 1, generator=generator)))
    return emitted
