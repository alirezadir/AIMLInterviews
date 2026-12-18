# Speculative Decoding

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> Speculative decoding lets a cheap draft propose several tokens that the target model verifies in one forward pass. Its output distribution is identical to sampling from the target alone. Interviewers ask about it to test both the probability proof and the systems intuition behind the speedup.

## What it is
Decoding is memory-bound. A forward pass on 1 token costs about as much wall-clock time as a pass on 5 tokens, because the expensive part is reading the weights. Speculative decoding uses that spare compute. A small **draft** model (or a draft head, or n-gram lookup) proposes $\gamma$ tokens autoregressively. The large **target** model then scores all of them in parallel. A rejection-sampling rule accepts a prefix of the draft and fixes the first rejected position, so every iteration produces between 1 and $\gamma + 1$ tokens.

The method is **lossless**. With the exact acceptance rule, each output token is distributed exactly as if sampled from the target. Speed depends only on how often the draft agrees with the target.

## The algorithm
Let $q(\cdot)$ be the draft distribution and $p(\cdot)$ the target distribution, both after the same temperature and top-p processing.

1. **Draft.** Sample $x_1, \dots, x_\gamma$ from the draft, recording $q_i(x_i)$ at each step.
2. **Verify.** Run the target once on the prefix plus $x_{1:\gamma}$. This gives $p_1, \dots, p_{\gamma+1}$, where $p_{\gamma+1}$ is the distribution after the last draft token.
3. **Accept or reject.** For $i = 1, \dots, \gamma$, draw $r \sim U(0,1)$ and accept $x_i$ if

$$
r < \min\left(1, \frac{p_i(x_i)}{q_i(x_i)}\right)
$$

4. **On the first rejection** at position $i$, sample a replacement from the residual distribution and stop:

$$
p'(x) = \frac{\max\big(0,\ p_i(x) - q_i(x)\big)}{\sum_{x'} \max\big(0,\ p_i(x') - q_i(x')\big)}
$$

5. **If all $\gamma$ are accepted,** sample one bonus token from $p_{\gamma+1}$.
6. Roll the draft and target KV caches back to the accepted length and repeat.

**Why it is exact.** The probability of emitting $x$ is $\min(p(x), q(x))$ from acceptance plus $\big(1 - \sum_{x'}\min(p(x'), q(x'))\big)\, p'(x)$ from rejection. These sum to $p(x)$.

**Greedy special case.** Accept $x_i$ if it equals $\arg\max p_i$. Otherwise emit $\arg\max p_i$ and stop.

**Expected speedup.** Let $\alpha = \mathbb{E}\big[\sum_x \min(p(x), q(x))\big]$ be the acceptance rate, treated as i.i.d. across positions. The expected tokens per target pass is

$$
\mathbb{E}[\text{tokens}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}
$$

If the draft costs $c$ times a target pass, the wall-clock speedup is $\dfrac{1 - \alpha^{\gamma+1}}{(1-\alpha)(\gamma c + 1)}$. With $\alpha = 0.8$, $\gamma = 4$, and $c = 0.05$, that is about $3.36 / 1.2 \approx 2.8\times$.

**Variants, one line each:**
- **Medusa** adds several extra decoding heads to the target that predict tokens $t+2, t+3, \dots$, and verifies a tree of candidates with tree attention.
- **EAGLE (1, 2, 3)** trains a light draft head that runs autoregressively on the target's hidden features. EAGLE-2 adds dynamic draft trees, and EAGLE-3 fuses multi-layer features. It is among the strongest practical drafters.
- **Lookahead decoding** uses Jacobi iterations to generate an n-gram pool from the target itself, so no draft model is needed.
- **Prompt lookup and n-gram drafting** copy spans from the prompt. This works well for editing, RAG, and code.
- **MTP heads** (DeepSeek-V3 multi-token prediction) are trained jointly with the model and reused as drafters at inference.

## What you should be able to write
- The full draft, verify, accept, and resample loop with the exact rule ([answer](../../MLC/problems/language_models/speculative_decoding.py), AIC-LLM-015).
- The proof that the output distribution equals $p$.
- The expected-tokens and speedup formulas, and the optimal $\gamma$ for a given $\alpha$ and $c$.
- KV-cache rollback after a partial acceptance ([KV cache answer](../../MLC/problems/language_models/kv_cache.py), AIC-LLM-007).

## Key trade-offs and focus points
- **The acceptance rate $\alpha$ is everything.** It depends on how well draft and target are aligned (same tokenizer, distilled draft), on the task (code and RAG are easy, creative writing is hard), and on temperature (higher temperature means lower $\alpha$).
- **Choosing $\gamma$.** A larger $\gamma$ has diminishing returns and wastes target compute on rejected tokens. Dynamic $\gamma$ and draft trees help.
- **Batch size.** Speedup shrinks at large batches because decode becomes compute-bound and the spare FLOPs are gone. Speculation pays most at low batch, in latency-sensitive serving.
- **Correctness pitfalls.** Applying different sampling transforms to $p$ and $q$ breaks exactness, as does forgetting the bonus token or not normalizing the residual distribution.
- **System cost.** You need to host and schedule a second model or head, keep two KV caches, and integrate with continuous batching.

## Questions to ask the interviewer
- Greedy or sampled decoding? At what temperature?
- Is a separate draft model available, with the same tokenizer, or should I use a head-based or n-gram drafter?
- What batch sizes and latency SLOs are we targeting?
- Must the output be exactly the target's distribution, or is approximate acceptance allowed?

## Common interview questions
- Prove that speculative sampling preserves the target distribution.
- Why sample from $\max(0, p - q)$ on rejection instead of from $p$?
- Derive the expected number of tokens per target forward pass.
- Why does speculative decoding help less at high batch sizes?
- Compare draft-model, Medusa, and EAGLE approaches.
- How do you handle the KV cache when tokens are rejected?
- When could speculative decoding be slower than normal decoding?

## Further reading
- [Fast Inference from Transformers via Speculative Decoding (Leviathan et al., 2022)](https://arxiv.org/abs/2211.17192)
- [Accelerating LLM Decoding with Speculative Sampling (Chen et al., 2023)](https://arxiv.org/abs/2302.01318)
- [EAGLE (Li et al., 2024)](https://arxiv.org/abs/2401.15077) and [Medusa (Cai et al., 2024)](https://arxiv.org/abs/2401.10774)
- Practice: [TorchLeet speculative-decoding](https://github.com/Exorust/TorchLeet/tree/main/v3/llm-inference/speculative-decoding)
