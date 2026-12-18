"""Tests for PyTorch language-model answers (skipped when torch is unavailable)."""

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

    from problems.language_models.beam_search import beam_search  # noqa: E402
    from problems.language_models.grouped_query_attention import (  # noqa: E402
        GroupedQueryAttention,
        kv_cache_bytes,
    )
    from problems.language_models.mini_transformer_lm import MiniTransformerLM  # noqa: E402
    from problems.language_models.multi_head_attention import MultiHeadAttention  # noqa: E402
    from problems.language_models.rms_norm import RMSNorm  # noqa: E402
    from problems.language_models.rotary_embedding import apply_rope, rope_cache  # noqa: E402
    from problems.language_models.speculative_decoding import speculative_verify  # noqa: E402


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class LanguageModelPyTorchAnswersTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def _reference_mha(self, module, x, **sdpa_kwargs):
        batch, length, d_model = x.shape
        q, k, v = module.qkv(x).split(d_model, dim=-1)
        q, k, v = (t.view(batch, length, module.n_heads, -1).transpose(1, 2) for t in (q, k, v))
        context = F.scaled_dot_product_attention(q, k, v, **sdpa_kwargs)
        return module.out(context.transpose(1, 2).reshape(batch, length, d_model))

    def test_mha_matches_sdpa_causal(self):
        module = MultiHeadAttention(16, 4)
        x = torch.randn(2, 5, 16)
        output = module(x, causal=True)
        self.assertEqual(output.shape, (2, 5, 16))
        torch.testing.assert_close(output, self._reference_mha(module, x, is_causal=True))

    def test_mha_key_padding_mask(self):
        module = MultiHeadAttention(8, 2)
        x = torch.randn(2, 4, 8)
        valid = torch.tensor([[True, True, True, False], [True, True, False, False]])
        output = module(x, key_padding_mask=valid)
        torch.testing.assert_close(output, self._reference_mha(module, x, attn_mask=valid[:, None, None, :]))
        # Changing a padded token must not affect outputs at the valid positions.
        changed = x.clone()
        changed[0, 3] += 10.0
        torch.testing.assert_close(module(changed, key_padding_mask=valid)[0, :3], output[0, :3])
        with self.assertRaises(ValueError):
            MultiHeadAttention(10, 3)

    def test_gqa_reduces_to_mha_and_mqa(self):
        x = torch.randn(2, 6, 16)
        for n_kv_heads in (4, 1):
            module = GroupedQueryAttention(16, 4, n_kv_heads)
            self.assertEqual(module.k_proj.out_features, n_kv_heads * 4)
            q = module.q_proj(x).view(2, 6, 4, 4).transpose(1, 2)
            k = module.k_proj(x).view(2, 6, n_kv_heads, 4).transpose(1, 2)
            v = module.v_proj(x).view(2, 6, n_kv_heads, 4).transpose(1, 2)
            if n_kv_heads == 1:  # MQA: every query head reads the single shared K/V head
                k, v = k.expand(2, 4, 6, 4), v.expand(2, 4, 6, 4)
            context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            expected = module.o_proj(context.transpose(1, 2).reshape(2, 6, 16))
            torch.testing.assert_close(module(x), expected)
        with self.assertRaises(ValueError):
            GroupedQueryAttention(16, 4, 3)

    def test_kv_cache_bytes(self):
        mha = kv_cache_bytes(n_layers=32, n_kv_heads=32, head_dim=128, seq_len=4096)
        gqa = kv_cache_bytes(n_layers=32, n_kv_heads=8, head_dim=128, seq_len=4096)
        self.assertEqual(mha, 2 * 1024**3)  # 2 GiB for a 7B-style fp16 model at 4k context
        self.assertEqual(mha // gqa, 4)

    def test_rms_norm(self):
        norm = RMSNorm(6, eps=1e-5)
        with torch.no_grad():
            norm.weight.copy_(torch.linspace(0.5, 1.5, 6))
        x = torch.randn(3, 4, 6)
        expected = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * norm.weight
        torch.testing.assert_close(norm(x), expected)
        if hasattr(torch.nn, "RMSNorm"):
            reference = torch.nn.RMSNorm(6, eps=1e-5)
            with torch.no_grad():
                reference.weight.copy_(norm.weight)
            torch.testing.assert_close(norm(x), reference(x))
        self.assertEqual(norm(x.to(torch.bfloat16)).dtype, torch.bfloat16)

    def test_rope_preserves_norm_and_offset(self):
        cos, sin = rope_cache(16, 8)
        q, k = torch.randn(2, 3, 5, 8), torch.randn(2, 3, 5, 8)
        q_rot, k_rot = apply_rope(q, k, cos, sin)
        torch.testing.assert_close(q_rot.norm(dim=-1), q.norm(dim=-1))
        torch.testing.assert_close(q_rot[..., 0, :], q[..., 0, :])  # position 0 is the identity
        # Decoding one token at position 4 with offset matches the full-sequence result.
        q_step, k_step = apply_rope(q[..., 4:5, :], k[..., 4:5, :], cos, sin, offset=4)
        torch.testing.assert_close(q_step, q_rot[..., 4:5, :])
        torch.testing.assert_close(k_step, k_rot[..., 4:5, :])

    def test_rope_score_depends_on_relative_position(self):
        cos, sin = rope_cache(16, 8)
        q_vec, k_vec = torch.randn(8), torch.randn(8)
        q = q_vec.expand(1, 1, 16, 8)
        k = k_vec.expand(1, 1, 16, 8)
        q_rot, k_rot = apply_rope(q, k, cos, sin)
        scores = q_rot[0, 0] @ k_rot[0, 0].T  # [m, n]
        torch.testing.assert_close(scores[5, 3], scores[2, 0])
        torch.testing.assert_close(scores[9, 9], scores[0, 0])
        self.assertFalse(torch.allclose(scores[5, 3], scores[5, 0]))

    def test_beam_search_beats_greedy(self):
        eos, a, b = 0, 1, 2

        def step_fn(prefixes):
            rows = []
            for tokens in prefixes:
                if tokens == []:
                    rows.append([0.1, 0.5, 0.4])
                elif tokens == [a]:
                    rows.append([0.35, 0.33, 0.32])
                elif tokens == [b]:
                    rows.append([0.9, 0.05, 0.05])
                else:
                    rows.append([0.9, 0.05, 0.05])
            return torch.tensor(rows).log()

        greedy = beam_search(step_fn, [], beam_width=1, max_new_tokens=3, eos_id=eos)
        beam = beam_search(step_fn, [], beam_width=2, max_new_tokens=3, eos_id=eos)
        self.assertEqual(greedy[0][0], [a, eos])
        self.assertEqual(beam[0][0], [b, eos])
        self.assertAlmostEqual(beam[0][1], math.log(0.36), places=5)
        normalized = beam_search(step_fn, [], beam_width=2, max_new_tokens=3, eos_id=eos, alpha=1.0)
        self.assertAlmostEqual(normalized[0][1], math.log(0.36) / 2, places=5)

    def test_speculative_first_token_matches_target(self):
        generator = torch.Generator().manual_seed(0)
        p = torch.tensor([[0.5, 0.2, 0.2, 0.1], [0.25, 0.25, 0.25, 0.25]])
        q = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
        counts = torch.zeros(4)
        trials = 20000
        for _ in range(trials):
            draft = torch.multinomial(q[0], 1, generator=generator)
            counts[speculative_verify(draft, q, p, generator=generator)[0]] += 1
        torch.testing.assert_close(counts / trials, p[0], atol=0.015, rtol=0.0)

    def test_speculative_accepts_all_when_draft_equals_target(self):
        generator = torch.Generator().manual_seed(1)
        p = torch.softmax(torch.randn(4, 6), dim=-1)
        draft = torch.tensor([1, 3, 5])
        for _ in range(50):
            emitted = speculative_verify(draft, p[:3], p, generator=generator)
            self.assertEqual(len(emitted), 4)
            self.assertEqual(emitted[:3], [1, 3, 5])

    def test_mini_lm_shapes_loss_and_causality(self):
        vocab = 50
        model = MiniTransformerLM(vocab, d_model=32, n_heads=4, n_layers=2, max_len=16).eval()
        ids = torch.randint(0, vocab, (2, 10))
        logits, loss = model(ids, ids)
        self.assertEqual(logits.shape, (2, 10, vocab))
        self.assertLess(abs(loss.item() - math.log(vocab)), 0.1)
        self.assertIs(model.head.weight, model.tok_emb.weight)

        changed = ids.clone()
        changed[:, 7] = (changed[:, 7] + 1) % vocab
        new_logits, _ = model(changed)
        torch.testing.assert_close(new_logits[:, :7], logits[:, :7])
        self.assertFalse(torch.allclose(new_logits[:, 7:], logits[:, 7:]))

        targets = torch.full_like(ids, -100)
        targets[:, 5] = ids[:, 5]
        _, masked_loss = model(ids, targets)
        expected = F.cross_entropy(logits[:, 4], ids[:, 5])
        torch.testing.assert_close(masked_loss, expected)


if __name__ == "__main__":
    unittest.main()
