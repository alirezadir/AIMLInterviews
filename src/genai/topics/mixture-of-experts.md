# Mixture of Experts (MoE)

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> MoE replaces the dense FFN with many expert FFNs and a router that sends each token to only a few of them. This decouples parameter count from per-token compute. Most frontier and open models (DeepSeek-V3, Qwen3-MoE, Mixtral, gpt-oss, Llama 4) use it, so routing and load balancing are common interview topics.

## What it is
A sparse MoE layer has $E$ expert networks, usually SwiGLU FFNs, and a small linear **router**. For each token, the router scores all experts, keeps the top-$k$, and returns the gate-weighted sum of those experts' outputs. A model can hold hundreds of billions of parameters while each token uses only a few billion. DeepSeek-V3 has 671B total parameters and 37B active. Mixtral 8x7B has 47B total and 13B active.

The hard parts are systems and optimization problems. Routers tend to collapse onto a few experts, so you need **load balancing**. Experts live on different GPUs, so you need **expert parallelism** with all-to-all communication. Per-expert buffers are fixed in size, so you need **capacity limits**.

## The algorithm
For token $x \in \mathbb{R}^d$ and router weights $W_r \in \mathbb{R}^{E \times d}$:

1. **Score.** Compute $s = \text{softmax}(W_r x)$. DeepSeek-V3 uses sigmoid affinities instead of softmax.
2. **Select.** Let $\mathcal{T} = \text{TopK}(s, k)$. Optionally renormalize the selected gates, $g_i = s_i / \sum_{j\in\mathcal{T}} s_j$. Taking a softmax over only the top-$k$ logits gives the same result.
3. **Dispatch and combine.** Compute $y = \sum_{i \in \mathcal{T}} g_i\, E_i(x)$, plus $\sum_{\text{shared}} E_s(x)$ if the model has shared experts.
4. **Implementation.** Sort or group tokens by expert, run each expert as a batched or grouped GEMM, then scatter the results back weighted by $g_i$.

**Load-balancing auxiliary loss** (Switch Transformer form). Over a batch of $T$ tokens, $f_i$ is the fraction of tokens routed to expert $i$ and $P_i$ is the mean router probability for expert $i$:

$$
\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{i=1}^{E} f_i\, P_i
$$

It equals $\alpha$ when routing is uniform. $f_i$ is not differentiable, so gradients flow through $P_i$. A typical value is $\alpha \approx 10^{-2}$. ST-MoE adds a **router z-loss**, $\frac{1}{T}\sum_t (\log\sum_i e^{z_{t,i}})^2$, to keep router logits small and stable.

**Capacity factor and token dropping.** Each expert processes at most

$$
C = \text{capacity factor} \cdot \frac{k \cdot T}{E}
$$

tokens per batch. Overflow tokens are dropped: they skip that expert and pass through on the residual path. A capacity factor of 1.0 to 1.25 is typical in training. Many modern systems are "dropless" (MegaBlocks-style grouped GEMMs), which avoids dropping at the cost of uneven per-expert work.

**Shared and fine-grained experts (DeepSeekMoE).** Split experts into many small ones (DeepSeek-V3 has 256 routed experts with top-8) and add one or more always-on **shared experts** that hold common knowledge. Routed experts can then specialize.

**Aux-loss-free balancing (DeepSeek-V3).** Add a per-expert bias $b_i$ to the scores only when choosing the top-$k$, not when computing the gate weights. After each step, decrease $b_i$ for overloaded experts and increase it for underloaded ones by a small $\gamma$. This balances load without an auxiliary-loss gradient that fights the language-modeling objective. A tiny sequence-level aux loss is kept as a safeguard.

**Expert parallelism (EP).** Experts are sharded across GPUs. Each MoE layer does an **all-to-all dispatch** (tokens go to the GPUs that hold their experts), local expert compute, then an **all-to-all combine**. EP is combined with data, tensor, and pipeline parallelism. Device-limited routing, which caps how many nodes a token can reach, bounds communication.

## What you should be able to write
- A top-$k$ router with capacity limits, gate renormalization, and dispatch and combine ([question bank](../../MLC/ai-coding.md), AIC-LLM-017).
- The Switch auxiliary loss from router probabilities and assignments.
- Capacity math: given $T$, $E$, $k$, and a capacity factor, compute the buffer size and expected drops.
- Parameter and FLOP accounting for total versus active parameters (AIC-LLM-019).
- The DeepSeek-V3 bias-update rule for aux-loss-free balancing.

## Key trade-offs and focus points
- **Memory versus compute.** All experts must sit in memory even though few are active. Inference is often memory- and communication-bound. Serving needs EP and high-bandwidth interconnect.
- **Choosing $k$ and $E$.** Larger $k$ improves quality but costs more compute and communication. Fine-grained experts with larger $k$ are the current trend.
- **Router collapse and instability.** Mitigations include an aux loss or bias balancing, z-loss, fp32 router math, and noisy routing early in training.
- **Token dropping** hurts quality and makes outputs depend on the batch. Dropless kernels or a generous capacity factor avoid it.
- **Batch effects at inference.** Small decode batches touch many experts with few tokens each, which underutilizes the GPU. Large-batch EP serving (DeepSeek-style) fixes this.
- **Fine-tuning MoE** is touchy. Freezing the router or keeping the balancing loss helps.

## Questions to ask the interviewer
- Training or serving? What is the hardware topology (GPUs per node, interconnect)?
- What are $E$, $k$, and the expert size? Are there shared experts?
- Are dropped tokens acceptable, or must routing be dropless?
- Should I balance with an aux loss or with bias-based (aux-loss-free) balancing?

## Common interview questions
- Why can MoE have 10x the parameters at roughly the same FLOPs per token?
- Write the Switch load-balancing loss and explain what each term measures.
- What is the capacity factor, and what happens to overflow tokens?
- Why do shared experts help?
- How does aux-loss-free balancing work, and why prefer it?
- Describe the communication pattern of expert parallelism.
- Why is MoE inference harder to make efficient than dense inference?

## Further reading
- [Switch Transformers (Fedus et al., 2021)](https://arxiv.org/abs/2101.03961)
- [DeepSeekMoE (Dai et al., 2024)](https://arxiv.org/abs/2401.06066) and [DeepSeek-V3 Technical Report (2024)](https://arxiv.org/abs/2412.19437)
- [Outrageously Large Neural Networks: Sparsely-Gated MoE (Shazeer et al., 2017)](https://arxiv.org/abs/1701.06538)
- Practice: [TorchLeet mixture-of-experts](https://github.com/Exorust/TorchLeet/tree/main/v3/modern-architectures/mixture-of-experts)
