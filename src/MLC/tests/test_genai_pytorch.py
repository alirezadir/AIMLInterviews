"""Tests for PyTorch generative-AI training answers (skipped when torch is unavailable)."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

HAS_TORCH = importlib.util.find_spec("torch") is not None

if HAS_TORCH:
    import torch
    import torch.nn.functional as F

    from problems.genai.grpo_advantages import group_relative_advantages, grpo_loss  # noqa: E402
    from problems.genai.ppo_clip_loss import ppo_clip_loss  # noqa: E402
    from problems.genai.sft_masked_loss import IGNORE_INDEX, build_sft_labels, sft_loss  # noqa: E402


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class GenAIPyTorchAnswersTest(unittest.TestCase):
    def test_sft_labels_mask_prompt_and_padding(self):
        ids = torch.tensor([[11, 12, 21, 22, 0], [13, 23, 24, 25, 26]])
        attention = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]])
        labels = build_sft_labels(ids, torch.tensor([2, 1]), attention)
        ignore = IGNORE_INDEX
        self.assertEqual(labels.tolist(), [[ignore, ignore, 21, 22, ignore], [ignore, 23, 24, 25, 26]])

    def test_sft_loss_uses_only_response_tokens(self):
        torch.manual_seed(0)
        ids = torch.tensor([[11, 12, 21, 22, 0]])
        labels = build_sft_labels(ids, torch.tensor([2]), torch.tensor([[1, 1, 1, 1, 0]]))
        logits = torch.randn(1, 5, 30)
        # Response tokens 21 and 22 are predicted from positions 1 and 2.
        expected = F.cross_entropy(logits[0, 1:3], torch.tensor([21, 22]))
        torch.testing.assert_close(sft_loss(logits, labels), expected)
        prompt_only = build_sft_labels(ids, torch.tensor([5]), torch.ones_like(ids))
        with self.assertRaises(ValueError):
            sft_loss(logits, prompt_only)

    def test_ppo_unclipped_values(self):
        logp = torch.log(torch.tensor([[0.5, 0.25]]))
        advantages = torch.tensor([[1.0, -2.0]])
        loss, stats = ppo_clip_loss(logp, logp, advantages, torch.ones(1, 2))
        self.assertAlmostEqual(loss.item(), 0.5)  # -mean([1, -2])
        self.assertEqual(stats["clip_fraction"], 0.0)
        self.assertAlmostEqual(stats["approx_kl"], 0.0)

    def test_ppo_clipping_region(self):
        old = torch.zeros(1, 3)
        new = torch.full((1, 3), math.log(1.5))  # ratio 1.5 > 1 + eps
        advantages = torch.tensor([[1.0, -1.0, 5.0]])
        mask = torch.tensor([[1.0, 1.0, 0.0]])  # third token ignored
        new.requires_grad_(True)
        loss, stats = ppo_clip_loss(new, old, advantages, mask, clip_eps=0.2)
        # A > 0 is capped at 1.2 * A; A < 0 keeps the more pessimistic 1.5 * A.
        self.assertAlmostEqual(loss.item(), -(1.2 - 1.5) / 2, places=6)
        self.assertEqual(stats["clip_fraction"], 1.0)
        self.assertAlmostEqual(stats["approx_kl"], 0.5 - math.log(1.5), places=6)
        loss.backward()
        self.assertEqual(new.grad[0, 0].item(), 0.0)  # clipped token has no gradient
        self.assertNotEqual(new.grad[0, 1].item(), 0.0)

    def test_group_relative_advantages(self):
        rewards = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 0.0]])
        advantages = group_relative_advantages(rewards)
        torch.testing.assert_close(advantages[0], torch.zeros(4))
        std = torch.tensor([1.0, 0.0, 1.0, 0.0]).std().item()
        expected = torch.tensor([0.5, -0.5, 0.5, -0.5]) / (std + 1e-6)
        torch.testing.assert_close(advantages[1], expected)

    def test_grpo_loss_values(self):
        logp = torch.log(torch.tensor([[0.5, 0.4, 0.3], [0.2, 0.6, 0.9]]))
        mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
        advantages = torch.tensor([1.0, -1.0])
        # Policy equals old and reference: ratio 1, KL 0, loss = -mean(advantages).
        loss = grpo_loss(logp, logp, logp, advantages, mask)
        self.assertAlmostEqual(loss.item(), 0.0, places=6)
        loss = grpo_loss(logp, logp, logp, torch.tensor([1.0, 1.0]), mask)
        self.assertAlmostEqual(loss.item(), -1.0, places=6)
        # Drifting from the reference adds a positive KL penalty.
        drifted = grpo_loss(logp, logp, logp - 0.5, torch.tensor([1.0, 1.0]), mask, beta=0.1)
        kl = math.exp(-0.5) + 0.5 - 1.0
        self.assertAlmostEqual(drifted.item(), -1.0 + 0.1 * kl, places=6)


if __name__ == "__main__":
    unittest.main()
