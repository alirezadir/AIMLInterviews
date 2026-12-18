# Transformer Block and Attention

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> The decoder-only Transformer block is the unit every LLM is built from, so interviewers use it to check that you can write attention with correct shapes and masks and that you can reason about its cost.

## What it is
Attention lets every token build its new representation as a weighted average of other tokens' value vectors. The weights come from how well the token's query matches each key. A Transformer block wraps attention and a position-wise feed-forward network (FFN) in residual connections and normalization layers. An LLM stacks dozens of these blocks.

Modern LLMs (Llama, Qwen, Mistral, DeepSeek) share the same recipe: a decoder-only stack with causal masking, a pre-norm residual layout, RMSNorm, a SwiGLU FFN, and RoPE for positions. They differ mainly in attention variant (GQA, MLA, sliding window) and in dense versus MoE FFNs.

## The algorithm
Notation: batch $B$, sequence length $T$, model width $d$, heads $h$, head size $d_h = d/h$.

1. **Project.** From $X \in \mathbb{R}^{B \times T \times d}$, compute $Q = XW_Q$, $K = XW_K$, $V = XW_V$. Reshape each to $(B, h, T, d_h)$.
2. **Score.** Compute $S = QK^\top / \sqrt{d_h}$ with shape $(B, h, T, T)$. The $\sqrt{d_h}$ term keeps the logit variance near 1 when the entries of $q$ and $k$ have unit variance. Without it, softmax saturates and gradients vanish.
3. **Mask.** Add $M$, where $M_{ij} = -\infty$ for disallowed pairs. A causal mask blocks $j > i$. A padding mask blocks key positions that are padding. Combine the two with a logical OR before filling.
4. **Normalize.** Apply a row-wise softmax over the key axis, using the max-subtraction trick for stability.
5. **Aggregate.** Compute $O = PV$ with shape $(B, h, T, d_h)$. Merge heads back to $(B, T, d)$ and apply $W_O$.

$$
\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_h}} + M\right)V
$$

**Pre-norm block** (used by almost every LLM since GPT-2):

$$
h = x + \text{MHA}(\text{Norm}(x)), \qquad y = h + \text{FFN}(\text{Norm}(h))
$$

Post-norm, $\text{Norm}(x + \text{Sublayer}(x))$, was the original layout. It is harder to train deep without learning-rate warmup because gradients pass through every norm on the residual path.

**FFN.** The classic version is $W_2\,\text{GELU}(W_1 x)$ with hidden size $4d$. SwiGLU uses three matrices:

$$
\text{FFN}(x) = W_2\big(\text{SiLU}(W_1 x) \odot W_3 x\big)
$$

The hidden size is usually about $\tfrac{8}{3}d$, which keeps the parameter count close to the $4d$ GELU version.

**Normalization.** LayerNorm subtracts the mean, divides by the standard deviation, then applies a gain and a bias. RMSNorm skips the mean and the bias:

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\tfrac{1}{d}\sum_i x_i^2 + \epsilon}} \odot g
$$

RMSNorm is cheaper, uses one fewer reduction, and matches LayerNorm quality in practice.

**Cost per layer.** Projections and FFN cost $O(T d^2)$. Attention scores and $PV$ cost $O(T^2 d)$. Naive attention stores a $T \times T$ matrix per head, which is $O(T^2)$ memory. Each layer has about $12d^2$ parameters with a $4d$ FFN ($4d^2$ for attention, $8d^2$ for the FFN).

## What you should be able to write
- Scaled dot-product attention with an optional boolean mask ([answer](../../MLC/problems/language_models/scaled_dot_product_attention.py), AIC-LLM-002).
- Causal and padding masks with explicit "True means keep" or "True means block" semantics ([answer](../../MLC/problems/language_models/causal_attention_mask.py), AIC-LLM-004).
- Multi-head attention with the split-heads and merge-heads reshapes ([answer](../../MLC/problems/language_models/multi_head_attention.py), AIC-LLM-009).
- RMSNorm and a comparison with LayerNorm ([answer](../../MLC/problems/language_models/rms_norm.py), AIC-LLM-011).
- A small pre-norm decoder-only LM forward pass ([answer](../../MLC/problems/language_models/mini_transformer_lm.py), AIC-LLM-020).
- A parameter count and FLOP estimate for a given config. The usual rule is about $2N$ FLOPs per token for the forward pass and $6N$ for training.

## Key trade-offs and focus points
- **Mask bugs are the most common failure.** A row that is fully masked gives NaN after softmax. Pad on the right for training, or make sure every query has at least one valid key.
- **Use dtype-safe fills.** Filling with `-inf` in fp16 can produce NaN. Many kernels use the dtype's minimum value instead.
- **Softmax runs over the key dimension** (the last axis), not the query dimension.
- **Quadratic cost** dominates past a few thousand tokens. FlashAttention removes the $O(T^2)$ memory but not the $O(T^2 d)$ compute. Sliding-window, sparse, and linear-attention variants cut compute at some quality cost.
- **Pre-norm versus post-norm.** Pre-norm trains stably at depth. Some recent models add extra norms, such as QK-norm or a norm after each sublayer, to control logit growth.
- **Weight tying** between the input embedding and output head saves parameters. Large models often leave them untied.

## Questions to ask the interviewer
- Is this encoder (bidirectional) or decoder (causal) attention, and do I need to handle padding?
- What tensor layout should I use: `(B, T, d)` or `(B, h, T, d_h)`? Is batch-first assumed?
- Should the mask be additive (float) or boolean, and what does `True` mean?
- Can I use `F.scaled_dot_product_attention`, or should I write it from primitives?
- Do you care about numerical stability in fp16 or bf16?

## Common interview questions
- Why divide by $\sqrt{d_k}$? Hint: variance of a dot product of $d_k$ unit-variance terms.
- What happens if every key in a row is masked? Hint: NaN, so guard it.
- Why multiple heads instead of one big head? Hint: different subspaces and patterns at the same cost.
- Pre-norm versus post-norm: which trains more stably, and why?
- Why did LLMs move from LayerNorm and GELU to RMSNorm and SwiGLU?
- What is the time and memory complexity of self-attention, and which term dominates at 128K context?
- Count the parameters in one Transformer block with $d = 4096$.
- Is attention permutation-equivariant? What breaks that symmetry?

## Further reading
- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762)
- [GLU Variants Improve Transformer (Shazeer, 2020)](https://arxiv.org/abs/2002.05202) and [RMSNorm (Zhang and Sennrich, 2019)](https://arxiv.org/abs/1910.07467)
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)
- Practice: [TorchLeet Implement-Attention-from-Scratch](https://github.com/Exorust/TorchLeet/tree/main/llm/Implement-Attention-from-Scratch), [TorchLeet Multi-Head-Attention](https://github.com/Exorust/TorchLeet/tree/main/llm/Multi-Head-Attention), [TorchLeet RMS-Norm](https://github.com/Exorust/TorchLeet/tree/main/llm/RMS-Norm)
