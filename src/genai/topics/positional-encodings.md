# Positional Encodings (Sinusoidal, Learned, RoPE, ALiBi)

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> Attention has no built-in sense of order, so position must be injected. Interviewers ask about this because RoPE and its context-extension tricks determine how far a model can generalize in sequence length.

## What it is
Self-attention without position information is permutation-equivariant: shuffling the input tokens shuffles the outputs the same way. A positional encoding breaks that symmetry. **Absolute** schemes add a vector to the token embedding: fixed sinusoids, or a learned table. **Relative** schemes make the attention score depend on the offset $m - n$ between query and key. RoPE does this by rotating $q$ and $k$, and ALiBi does it by adding a distance penalty to the logits.

Almost every current open LLM uses RoPE. Long-context variants change RoPE's frequencies, using position interpolation, NTK-aware scaling, or YaRN, and then fine-tune briefly on long sequences.

## The algorithm
**Sinusoidal (absolute, fixed).** For position $p$ and dimension pair $i \in [0, d/2)$:

$$
PE_{p,2i} = \sin\left(p / 10000^{2i/d}\right), \qquad PE_{p,2i+1} = \cos\left(p / 10000^{2i/d}\right)
$$

The wavelengths form a geometric sequence. $PE_{p+k}$ is a linear function (a rotation) of $PE_p$, which makes relative offsets easy to learn. The encoding is added to the embeddings once, at the input.

**Learned absolute.** This is a trainable table of shape $(L_{\max}, d)$, as in GPT-2 and BERT. It cannot represent positions beyond $L_{\max}$.

**RoPE (rotary).** Split each head vector of size $d_h$ into $d_h/2$ pairs. Pair $i$ has frequency $\theta_i = b^{-2i/d_h}$, with base $b = 10^4$ in the original paper. Llama 3 uses $5 \times 10^5$. At position $m$, rotate each pair by angle $m\theta_i$:

$$
\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix} =
\begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix}
\begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}
$$

1. Precompute $\cos$ and $\sin$ tables of shape $(T, d_h/2)$.
2. Apply the rotation to $Q$ and $K$ after projection and before the dot product. Never apply it to $V$.
3. Rotations are orthogonal, so $\langle R_m q, R_n k \rangle = q^\top R_{n-m} k$. The score depends only on the offset, and norms are preserved.

Two layouts exist. The paper rotates **interleaved** pairs $(x_{2i}, x_{2i+1})$. GPT-NeoX, Llama in Hugging Face, and many tutorials use **split halves** $(x_i, x_{i+d_h/2})$ with `rotate_half(x) = [-x2, x1]`. Both are valid, but checkpoints are tied to one layout.

**Context extension** (from a trained length $L$ to $L' = sL$):
- **Position Interpolation (PI)** rescales positions as $m \to m/s$, so the model only sees angles it saw in training. It needs a short fine-tune, and it blurs high-frequency (local) dimensions.
- **NTK-aware scaling** raises the base instead, $b' = b \cdot s^{d_h/(d_h-2)}$. This stretches low frequencies a lot and leaves high frequencies nearly unchanged. It often works without fine-tuning.
- **YaRN** interpolates per frequency. Dimensions whose wavelength is much shorter than $L$ are left alone, those longer than $L$ are fully interpolated, and a ramp blends the range between. It also scales logits by a temperature $\sqrt{1/t} \approx 0.1\ln s + 1$. It is the common choice for extensions of 4x to 32x. Llama 3.1 uses a similar piecewise frequency rule.

**ALiBi.** Use no embeddings at all. Add a per-head linear penalty to the logits, $S_{ij} \mathrel{+}= -m_h (i - j)$, with slopes $m_h$ forming a geometric sequence such as $2^{-8k/h}$ for $k = 1, \dots, h$. It extrapolates reasonably to longer inputs. Most new models chose RoPE instead.

## What you should be able to write
- A sinusoidal table, including the odd-$d$ edge case ([answer](../../MLC/problems/language_models/sinusoidal_position_encoding.py), AIC-LLM-005).
- RoPE for batched $Q, K$ of shape $(B, h, T, d_h)$ with cached cos and sin tables and a position offset for decoding with a KV cache ([answer](../../MLC/problems/language_models/rotary_embedding.py), AIC-LLM-012).
- A proof of the relative property $\langle R_m q, R_n k\rangle = q^\top R_{n-m}k$.
- The ALiBi bias matrix for $h$ heads.
- The PI and NTK base-change formulas for a given scale $s$.

## Key trade-offs and focus points
- **Where position is applied.** Absolute encodings are added once at the input. RoPE is applied to Q and K in every layer. ALiBi is added to the logits in every layer.
- **Decode offsets.** With a KV cache, the new token's position is `past_len`, not 0. This is a classic bug.
- **Cached keys are already rotated.** Changing the RoPE scaling mid-sequence invalidates the cache.
- **Precision.** Compute angles in fp32. In bf16, $m\theta_i$ loses precision at large $m$.
- **Extrapolation.** Plain RoPE fails beyond the trained length because of unseen rotation angles. Long context needs PI, NTK, or YaRN plus long-sequence data, and evaluation on needle-in-a-haystack and RULER-style tasks.
- **Partial RoPE.** Some models rotate only part of $d_h$, such as MLA's decoupled RoPE key or NoPE layers interleaved with RoPE layers.

## Questions to ask the interviewer
- Which RoPE layout should I match: interleaved or split halves?
- Do I need to support a KV cache, meaning a position offset for new tokens?
- What is the target context length relative to the training length?
- Is fine-tuning on long data allowed, or must the extension work zero-shot?

## Common interview questions
- Why is attention permutation-equivariant without positional information?
- Derive why RoPE makes the dot product depend only on $m - n$.
- Why is RoPE applied to Q and K but not to V?
- Compare position interpolation, NTK-aware scaling, and YaRN.
- Why can't learned absolute embeddings extrapolate?
- How does ALiBi bias attention, and what inductive bias does it add (recency)?
- What goes wrong if you forget the position offset during cached decoding?

## Further reading
- [RoFormer: Rotary Position Embedding (Su et al., 2021)](https://arxiv.org/abs/2104.09864)
- [YaRN: Efficient Context Window Extension (Peng et al., 2023)](https://arxiv.org/abs/2309.00071) and [Position Interpolation (Chen et al., 2023)](https://arxiv.org/abs/2306.15595)
- [ALiBi: Train Short, Test Long (Press et al., 2021)](https://arxiv.org/abs/2108.12409)
- Practice: [TorchLeet Rotary-Positional-Embedding](https://github.com/Exorust/TorchLeet/tree/main/llm/Rotary-Positional-Embedding), [TorchLeet Sinusoidal-Positional-Embedding](https://github.com/Exorust/TorchLeet/tree/main/llm/Sinusoidal-Positional-Embedding)
