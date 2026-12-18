# Grouped-Query and Multi-Query Attention (plus MLA)

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> GQA and MQA shrink the KV cache by sharing key and value heads across query heads. Interviewers use them to test whether you understand that LLM decoding is limited by memory bandwidth, and whether you can do the KV-memory arithmetic.

## What it is
In multi-head attention (MHA), each of the $h$ query heads has its own key and value head. During decoding, every step reads the whole KV cache from HBM, so cache size sets both the memory footprint and the per-token latency. **Multi-query attention (MQA)** keeps $h$ query heads but uses a single K/V head that all of them share. **Grouped-query attention (GQA)** sits in between: $g$ K/V heads, each shared by a group of $h/g$ query heads. GQA with 8 KV heads is the default in Llama 2 70B, Llama 3, Mistral, and Qwen.

**Multi-head latent attention (MLA)** from DeepSeek-V2 and V3 goes further. It caches one small latent vector per token and reconstructs per-head keys and values from it with up-projections.

## The algorithm
Notation: $h$ query heads, $g$ KV heads ($g$ divides $h$), head size $d_h$.

1. Project $Q = XW_Q$ to shape $(B, h, T, d_h)$. Project $K = XW_K$ and $V = XW_V$ to shape $(B, g, T, d_h)$. Note that $W_K$ and $W_V$ are $d \times g d_h$, not $d \times d$.
2. Cache only $K$ and $V$ with their $g$ heads.
3. At attention time, query head $j$ uses KV head $\lfloor j / (h/g) \rfloor$. Either `repeat_interleave` K and V along the head axis by $h/g$, or reshape Q to $(B, g, h/g, T, d_h)$ and broadcast, which avoids the copy.
4. Run standard scaled dot-product attention and merge heads.

Special cases: $g = h$ is MHA and $g = 1$ is MQA.

**KV-cache memory** (the factor 2 counts K and V):

$$
\text{bytes} = 2 \cdot n_{\text{layers}} \cdot g \cdot d_h \cdot T \cdot B \cdot \text{bytes per element}
$$

For example, Llama 3 70B has 80 layers, $g = 8$, $d_h = 128$, and uses bf16. That is $2 \cdot 80 \cdot 8 \cdot 128 \cdot 2 = 327{,}680$ bytes, about 320 KiB per token. A 128K-token sequence needs about 40 GiB. With MHA ($g = 64$), it would need 8x as much.

**Uptraining.** An MHA checkpoint can be converted to GQA by mean-pooling the K and V heads within each group and then continuing pre-training for about 5% of the original compute (Ainslie et al., 2023).

**MLA in brief.**
1. Compress each token into a latent $c^{KV} = W_{DKV} x$ with $d_c \ll h d_h$. DeepSeek-V3 uses $d_c = 512$.
2. Reconstruct keys and values as $k = W_{UK} c^{KV}$ and $v = W_{UV} c^{KV}$.
3. RoPE does not commute with $W_{UK}$, so MLA adds a separate small key of $d_h^R = 64$ dimensions that carries RoPE and is shared across heads.
4. Cache $c^{KV}$ plus the RoPE key: $512 + 64 = 576$ elements per token per layer.
5. At inference, $W_{UK}$ is absorbed into the query projection and $W_{UV}$ into the output projection, so the full K and V are never materialized.

## What you should be able to write
- GQA from scratch with the correct K/V projection widths and grouping ([answer](../../MLC/problems/language_models/grouped_query_attention.py), AIC-LLM-010).
- A check that GQA with $g = h$ matches MHA ([MHA answer](../../MLC/problems/language_models/multi_head_attention.py), AIC-LLM-009).
- KV-cache, weight, and activation memory for a given model and workload (AIC-LLM-019).
- The max batch size that fits: (HBM − weights − overhead) / (KV bytes per token × sequence length).

## Key trade-offs and focus points
- **Quality versus memory.** MQA can lose quality and training stability. GQA with 8 KV heads recovers nearly all of MHA's quality and gives most of MQA's speedup.
- **Tensor parallelism.** With MQA, the single KV head is replicated on every TP rank. GQA with $g \geq$ TP degree shards cleanly. This is one reason $g = 8$ is common (8 GPUs per node).
- **Decode speed.** Smaller KV means fewer bytes read per step, so lower inter-token latency and larger feasible batches. Prefill FLOPs barely change.
- **MLA** gives a smaller cache than GQA with MHA-like quality. The costs are more complex kernels, the decoupled-RoPE detail, and extra up-projection FLOPs. These are cheap during decoding because decoding is memory-bound.
- **Other KV reducers** combine with these: sliding-window layers (AIC-LLM-014), cross-layer KV sharing, and KV-cache quantization to FP8 or INT4.

## Questions to ask the interviewer
- What are the model config and serving target (context length, batch size, GPU type and HBM)?
- Do you care more about memory footprint, decode latency, or quality?
- What tensor-parallel degree will serve this model? That constrains $g$.
- Are we training from scratch or converting an existing MHA checkpoint?

## Common interview questions
- Why does reducing KV heads speed up decoding but barely change prefill?
- Compute the KV cache for a 7B MHA model at 4K context and batch 32.
- How do you convert an MHA checkpoint to GQA?
- What breaks with MQA under tensor parallelism?
- How does MLA cut the cache, and why does it need a decoupled RoPE key?
- Implement GQA without materializing repeated K/V tensors.

## Further reading
- [GQA: Training Generalized Multi-Query Transformer Models (Ainslie et al., 2023)](https://arxiv.org/abs/2305.13245)
- [Fast Transformer Decoding: One Write-Head is All You Need (Shazeer, 2019)](https://arxiv.org/abs/1911.02150)
- [DeepSeek-V2 (MLA) (DeepSeek-AI, 2024)](https://arxiv.org/abs/2405.04434)
- Practice: [TorchLeet Grouped-Query-Attention](https://github.com/Exorust/TorchLeet/tree/main/llm/Grouped-Query-Attention)
