# FlashAttention

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> FlashAttention computes exact attention without writing the $N \times N$ score matrix to GPU memory. Interviewers use it to test IO-aware thinking: the online-softmax recurrence, tiling, and why memory traffic matters more than FLOPs.

## What it is
Standard attention writes $S = QK^\top$ and $P = \text{softmax}(S)$ to HBM and reads them back. For long sequences, those $O(N^2)$ reads and writes dominate run time, even though the FLOPs are the same. FlashAttention fuses the whole operation into one kernel. It loads tiles of Q, K, and V into on-chip SRAM, computes partial scores, and merges them with an **online softmax**, so the full matrix never exists in HBM.

The result is **exact**, not an approximation. Extra memory drops from $O(N^2)$ to $O(N)$, and wall-clock time improves by several times. FLOPs stay at $O(N^2 d)$. It is the default attention backend in PyTorch SDPA, vLLM, and every major training stack.

## The algorithm
**Forward pass** for one Q tile $Q_i$ of shape $(B_r, d)$, looping over K and V tiles $K_j, V_j$ of shape $(B_c, d)$. Initialize $m = -\infty$, $\ell = 0$, $O = 0$ (one value per row).

1. Load $Q_i$ into SRAM once.
2. For each $j$: load $K_j$ and $V_j$, then compute $S_{ij} = Q_i K_j^\top / \sqrt{d}$ with shape $(B_r, B_c)$. Apply the causal mask inside the tile, and skip tiles that are entirely masked.
3. Update the running statistics:

$$
m^{\text{new}} = \max\big(m,\ \text{rowmax}(S_{ij})\big), \qquad \tilde P = e^{S_{ij} - m^{\text{new}}}
$$

$$
\ell^{\text{new}} = e^{m - m^{\text{new}}}\,\ell + \text{rowsum}(\tilde P), \qquad
O^{\text{new}} = e^{m - m^{\text{new}}}\, O + \tilde P V_j
$$

4. After the last tile, $O_i = O / \ell$. Save the log-sum-exp $L_i = m + \log \ell$ for the backward pass.

The factor $e^{m - m^{\text{new}}}$ rescales earlier partial sums whenever a larger max appears. This is the same trick as a numerically stable, streaming log-sum-exp.

**Backward pass.** Instead of storing $P$, recompute $S$ and $P = e^{S - L}$ tile by tile from Q, K, V, and $L$. Then form $dV$, $dP$, $dS = P \odot (dP - D)$ with $D = \text{rowsum}(dO \odot O)$, and from these $dQ$ and $dK$. Recomputing costs extra FLOPs but saves far more HBM traffic. This is selective activation checkpointing applied inside the kernel.

**IO complexity.** Standard attention makes $\Theta(Nd + N^2)$ HBM accesses. FlashAttention makes $\Theta(N^2 d^2 / M)$, where $M$ is SRAM size, which is many times fewer for typical $d$ and $M$.

**Versions:**
- **FA1 (2022)** introduced tiling, online softmax, and recomputation. The outer loop runs over K and V blocks.
- **FA2 (2023)** swaps the loops so the outer loop is over Q blocks, parallelizes across sequence length as well as batch and heads, and delays the $1/\ell$ rescale to the end, which cuts non-matmul FLOPs. It splits work across warps by Q rows to avoid shared-memory reductions. It is about 2x faster than FA1.
- **FA3 (2024, Hopper)** uses warp specialization (producer warps issue async TMA loads, consumer warps run WGMMA), overlaps softmax with matmuls in a ping-pong schedule, and adds an FP8 path with block quantization and incoherent processing. It reaches about 75% of H100 peak in FP16.
- **FA4 (2025, Blackwell)** targets Blackwell GPUs.
- **Flash-Decoding (split-KV)** handles the decode case ($q$ length 1, long KV). It splits the KV across thread blocks and merges the partial results with the same log-sum-exp rule.

## What you should be able to write
- A tiled, pure-PyTorch attention with online softmax that matches naive attention to float tolerance and never allocates $N \times N$.
- The online-softmax recurrence and a proof that merging two partial (max, sum, output) states is exact.
- The backward recomputation and why the forward pass saves $L$ instead of $P$.
- An HBM-traffic comparison of naive and tiled attention for a given $N$, $d$, and SRAM size.
- Baseline: [scaled dot-product attention](../../MLC/problems/language_models/scaled_dot_product_attention.py) (AIC-LLM-002).

## Key trade-offs and focus points
- **FlashAttention does not reduce FLOPs** or the quadratic compute. Long-context cost still grows as $N^2$. Use sliding windows, sparse attention, or ring or context parallelism beyond that.
- **Tile sizes** are limited by SRAM per SM and by register pressure. Larger head sizes ($d = 256$) force smaller tiles.
- **Causal masking** lets the kernel skip about half the tiles, nearly a 2x speedup.
- **Numerics.** Accumulate $m$, $\ell$, and $O$ in fp32 even with bf16 inputs. FP8 needs care with outliers.
- **Features that complicate kernels:** ALiBi or soft-capping, arbitrary masks (FlexAttention handles these), paged KV, variable-length packing, GQA head mapping.
- **Ring Attention** applies the same merge rule across devices. Each GPU holds a Q chunk while K and V chunks rotate around a ring.

## Questions to ask the interviewer
- Training (forward and backward) or inference (prefill or decode)?
- Which GPU generation? That determines whether FA3-style asynchrony or FP8 applies.
- What are the head size, sequence lengths, and mask type (causal, sliding window, document masking)?
- Should I write it in PyTorch, Triton, or CUDA? Is correctness or performance the focus?

## Common interview questions
- Why is naive attention memory-bound, and what does "IO-aware" mean?
- Derive the online-softmax update and show it gives the exact softmax.
- What does FlashAttention store for the backward pass, and why recompute instead of storing $P$?
- Does FlashAttention change the time complexity? The memory complexity?
- What changed from FA1 to FA2 to FA3?
- How is decode-time attention different, and what does Flash-Decoding do?
- How does Ring Attention extend the same idea across GPUs?

## Further reading
- [FlashAttention (Dao et al., 2022)](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2 (Dao, 2023)](https://arxiv.org/abs/2307.08691) and [FlashAttention-3 (Shah et al., 2024)](https://arxiv.org/abs/2407.08608)
- [Online normalizer calculation for softmax (Milakov and Gimelshein, 2018)](https://arxiv.org/abs/1805.02867)
- Practice: [TorchLeet flash-attention-triton](https://github.com/Exorust/TorchLeet/tree/main/v3/gpu-systems/flash-attention-triton), [TorchLeet ring-attention](https://github.com/Exorust/TorchLeet/tree/main/v3/gpu-systems/ring-attention)
