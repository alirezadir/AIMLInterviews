"""Beam search decoding with completed beams and length normalization.

Interview prompt: decode from a next-token scorer with beam width k, move
EOS-terminated hypotheses to a finished list, stop early when possible, and rank
finished hypotheses by length-normalized log probability.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

StepFn = Callable[[list[list[int]]], torch.Tensor]


def length_normalized(score: float, length: int, alpha: float) -> float:
    """Divide the summed log probability by length**alpha (alpha=0 disables)."""
    return score / (max(length, 1) ** alpha)


def beam_search(
    step_fn: StepFn,
    prefix: Sequence[int],
    *,
    beam_width: int,
    max_new_tokens: int,
    eos_id: int,
    alpha: float = 0.0,
) -> list[tuple[list[int], float]]:
    """Return finished (generated_tokens, normalized_score), best first.

    `step_fn(prefixes)` returns a [len(prefixes), vocab] tensor of log probs.
    """
    if beam_width < 1 or max_new_tokens < 1 or alpha < 0:
        raise ValueError("beam_width and max_new_tokens must be positive, alpha >= 0")
    beams: list[tuple[list[int], float]] = [(list(prefix), 0.0)]
    finished: list[tuple[list[int], float]] = []
    start = len(prefix)

    for _ in range(max_new_tokens):
        log_probs = step_fn([tokens for tokens, _ in beams])
        if log_probs.ndim != 2 or log_probs.shape[0] != len(beams):
            raise ValueError("step_fn must return [num_beams, vocab] log probs")
        # Score every (beam, token) extension, keep the top 2k so k live beams survive EOS.
        totals = torch.tensor([score for _, score in beams])[:, None] + log_probs
        top = torch.topk(totals.flatten(), min(2 * beam_width, totals.numel()))
        vocab = log_probs.shape[1]
        next_beams = []
        for score, flat in zip(top.values.tolist(), top.indices.tolist()):
            tokens = beams[flat // vocab][0] + [flat % vocab]
            if flat % vocab == eos_id:
                finished.append((tokens[start:], length_normalized(score, len(tokens) - start, alpha)))
            else:
                next_beams.append((tokens, score))
            if len(next_beams) == beam_width:
                break
        beams = next_beams
        if len(finished) >= beam_width or not beams:
            break

    if not finished:  # hit max_new_tokens: fall back to live beams
        finished = [(t[start:], length_normalized(s, len(t) - start, alpha)) for t, s in beams]
    return sorted(finished, key=lambda item: item[1], reverse=True)[:beam_width]
