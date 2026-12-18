# Decoding Strategies

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> Decoding turns next-token distributions into text. Interviewers ask about it because candidates are expected to implement samplers correctly and to explain how each knob affects quality, diversity, and determinism.

## What it is
At each step the model outputs logits $z \in \mathbb{R}^{V}$ over the vocabulary. A decoding strategy picks the next token. **Search methods** (greedy, beam) look for high-likelihood sequences. They suit tasks with one correct answer, such as translation or short extraction. **Sampling methods** draw from a modified distribution, using temperature, top-k, top-p, or min-p. They are the default for chat and creative generation because maximum-likelihood text from LLMs tends to be bland and repetitive.

On top of either, **logit processors** apply repetition penalties, bans, and biases. **Constrained decoding** masks out tokens that would violate a grammar or JSON schema.

## The algorithm
**Greedy.** Pick $x_t = \arg\max_v z_v$. It is deterministic and fast, but it can loop and misses better sequences.

**Beam search** with width $W$:
1. Keep $W$ hypotheses with their cumulative log-probabilities $\sum_t \log p(x_t \mid x_{<t})$.
2. Expand each with its top candidates using `log_softmax`, then keep the best $W$ of the $W \times V$ candidates.
3. Move hypotheses that emit EOS to a finished list. Stop when $W$ are finished or the best unfinished hypothesis cannot beat the worst finished one.
4. Rank finished hypotheses with **length normalization**, because raw log-probability favors short outputs:

$$
\text{score}(y) = \frac{\log p(y)}{|y|^{\alpha}} \quad\text{or GNMT's}\quad \frac{\log p(y)}{\big((5 + |y|)/6\big)^{\alpha}}, \qquad \alpha \in [0.6, 1]
$$

**Temperature.** Sample from $p = \text{softmax}(z / \tau)$. $\tau \to 0$ approaches greedy, and $\tau > 1$ flattens the distribution. Treat $\tau = 0$ as an explicit greedy branch, not as division by zero.

**Top-k.** Keep the $k$ largest logits, set the rest to $-\infty$, then softmax and sample. A fixed $k$ is too wide when the model is confident and too narrow when it is uncertain.

**Top-p (nucleus).** Sort probabilities in descending order and keep the smallest prefix whose cumulative mass is at least $p$. Mask a sorted token when the cumulative sum before it is already $\geq p$. This always keeps the top token. Renormalize, sample, and map the index back through the sort permutation.

**Min-p.** Keep tokens with $p_v \geq p_{\min} \cdot \max_u p_u$. The cutoff scales with the model's confidence, which keeps diversity at high temperatures without admitting junk tokens.

**Repetition controls:**
- **CTRL-style repetition penalty** $\theta > 1$: for tokens already generated, divide positive logits by $\theta$ and multiply negative logits by $\theta$.
- **Frequency and presence penalties** (OpenAI style): $z_v \leftarrow z_v - c_v \cdot \lambda_{\text{freq}} - \mathbb{1}[c_v > 0]\cdot \lambda_{\text{pres}}$, where $c_v$ is the count of $v$ so far.
- **No-repeat n-gram** bans any token that would complete an n-gram already in the output.

**Constrained or structured decoding.** Compile a JSON schema, regex, or context-free grammar into an automaton over **tokens**. At each step, set the logits of invalid tokens to $-\infty$. Engines such as XGrammar, llguidance, and Outlines precompute token masks so the overhead is near zero, and are built into vLLM and SGLang. Watch for token-boundary effects, where one token spans several grammar symbols.

**Typical order.** Apply penalties and biases, then temperature, then top-k, top-p, and min-p filters, then sampling. The order differs between libraries, and the order changes the result.

## What you should be able to write
- Temperature, top-k, and top-p sampling with batched tensors and edge cases ($k = 1$, $p \to 0$, $\tau \to 0$) ([answer](../../MLC/problems/language_models/top_k_top_p_sampling.py), AIC-LLM-006).
- Beam search with EOS handling, finished beams, and length normalization ([answer](../../MLC/problems/language_models/beam_search.py), AIC-LLM-013).
- Min-p and the repetition, frequency, and presence penalties as logit processors.
- A JSON-mode token mask from a tiny finite-state machine.
- Sampling inside speculative decoding, where draft and target need the same transforms ([speculative decoding](speculative-decoding.md)).

## Key trade-offs and focus points
- **Search versus sampling.** Beam search raises likelihood but often lowers human-judged quality in open-ended generation, which leads to degeneration and repetition. It is still useful for constrained, short-output tasks.
- **Wide beams can hurt.** Very wide beams often give worse outputs (the "beam search curse") and cost $W$ times the KV cache.
- **Determinism.** Greedy decoding at $\tau = 0$ is still not bit-reproducible across batch sizes and hardware, because floating-point reductions run in different orders.
- **Reasoning models** are usually sampled at $\tau \approx 0.6$ to $1.0$ with top-p. Greedy decoding can cause loops in long chains of thought. Follow the vendor's recommended settings.
- **Penalties distort semantics.** A repetition penalty also penalizes legitimately repeated tokens, such as code syntax or names.
- **Self-consistency and best-of-N** sample several outputs and pick by vote or reward model. They trade compute for accuracy.

## Questions to ask the interviewer
- Is the task open-ended (chat, creative) or does it have one correct answer (translation, extraction, code)?
- Do outputs need to be reproducible, or follow a schema such as JSON or function calls?
- Batched or single-sequence sampling? Should I support per-request parameters?
- Which libraries' semantics should I match for the order of top-k, top-p, and penalties?

## Common interview questions
- Implement top-p sampling. Why subtract the current probability before comparing with $p$?
- Why does beam search need length normalization?
- Top-k versus top-p versus min-p: when does each fail?
- What does temperature do to entropy? What is the limit as $\tau \to 0$?
- How do repetition, frequency, and presence penalties differ?
- How would you guarantee valid JSON output from an LLM?
- Why is beam search rarely used for chat models?

## Further reading
- [The Curious Case of Neural Text Degeneration (Holtzman et al., 2019)](https://arxiv.org/abs/1904.09751)
- [Min-p Sampling (Nguyen et al., 2024)](https://arxiv.org/abs/2407.01082)
- [XGrammar: Efficient Structured Generation (Dong et al., 2024)](https://arxiv.org/abs/2411.15100)
- Practice: [TorchLeet beam-search](https://github.com/Exorust/TorchLeet/tree/main/v3/llm-decoding/beam-search), [TorchLeet top-p-sampling](https://github.com/Exorust/TorchLeet/tree/main/v3/llm-decoding/top-p-sampling), [TorchLeet top-k-sampling](https://github.com/Exorust/TorchLeet/tree/main/v3/llm-decoding/top-k-sampling), [TorchLeet temperature-sampling](https://github.com/Exorust/TorchLeet/tree/main/v3/llm-decoding/temperature-sampling)
