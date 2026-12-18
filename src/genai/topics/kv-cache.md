# KV Cache and PagedAttention

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> The KV cache turns autoregressive decoding from quadratic recomputation into one incremental step per token. PagedAttention is how servers manage that cache without wasting memory. Together they are the most asked-about piece of LLM inference.

## What it is
In a causal decoder, the keys and values of earlier tokens never change. A **KV cache** stores them per layer, so each new step only projects the newest token and attends over the stored K and V. Inference then has two phases. **Prefill** processes the whole prompt in parallel and fills the cache. It is compute-bound. **Decode** generates one token per step, reading every cached K and V and the full weights. It is memory-bandwidth-bound.

At serving scale, the KV cache, not the weights, limits how many requests fit on a GPU. **PagedAttention** (vLLM) stores the cache in fixed-size blocks and maps them through a per-request block table, like virtual-memory pages. This removes most fragmentation and enables sharing.

## The algorithm
**Cached attention, per layer:**
1. **Prefill.** For prompt length $T_p$, compute $K, V$ of shape $(B, g, T_p, d_h)$, store them, and run causal attention over the prompt.
2. **Decode step $t$.** Compute $q, k, v$ for one token, with shape $(B, \cdot, 1, d_h)$. Append $k$ and $v$ to the cache. Attend $q$ over all $t$ cached keys. No causal mask is needed because the cache holds only the past. Apply RoPE at position $t$, not 0.
3. Per-step attention cost drops from $O(t^2 d)$ (recomputing everything) to $O(t d)$.

**Memory:**

$$
\text{KV bytes} = 2 \cdot n_{\text{layers}} \cdot n_{\text{kv heads}} \cdot d_h \cdot T \cdot B \cdot \text{bytes per element}
$$

For Llama 2 7B (32 layers, 32 KV heads, $d_h = 128$, fp16), that is 0.5 MiB per token, so a 4K-token sequence needs 2 GiB. A batch of 16 needs 32 GiB, more than double the 13.5 GB of weights.

**Why decode is bandwidth-bound.** Each step reads all weights ($2N$ bytes in bf16) plus the KV cache, while doing about $2N$ FLOPs per sequence. That is roughly 1 FLOP per byte at batch 1, far below the hundreds of FLOPs per byte an H100 needs to be compute-bound. Batching amortizes the weight reads, but each sequence still reads its own KV.

**PagedAttention:**
1. Split each sequence's cache into blocks of $B_s$ tokens (vLLM's default is 16).
2. Keep a global pool of physical blocks and a per-sequence block table that maps logical block $i$ to a physical block.
3. Allocate a new block only when the last one fills. Waste is limited to the partly filled last block, under 4% in the vLLM paper, compared with 60 to 80% for contiguous max-length pre-allocation.
4. The attention kernel gathers K and V through the block table.
5. **Sharing.** Blocks carry reference counts. Parallel samples and beam search share prompt blocks and use copy-on-write when they diverge.
6. **Prefix caching.** Hash each full block by its tokens plus its prefix. A new request whose prompt starts with cached blocks, such as a system prompt or earlier chat turns, reuses them and skips that part of prefill. Unused blocks are evicted with LRU.

## What you should be able to write
- An append-only KV cache with prefill and decode that matches full recomputation exactly ([answer](../../MLC/problems/language_models/kv_cache.py), AIC-LLM-007).
- Cached multi-head or GQA attention where $q$ has length 1 and K/V have length $t$ ([GQA answer](../../MLC/problems/language_models/grouped_query_attention.py)).
- The KV memory formula and the max concurrent sequences for a given GPU (AIC-LLM-019).
- A block allocator: a free list, block tables, append-token logic, and freeing on completion.

## Key trade-offs and focus points
- **Pre-allocated versus dynamic.** `torch.cat` on every step re-copies the cache, which is $O(t)$ per step. Use a pre-allocated buffer with a write index, or a paged pool.
- **Shrinking the cache.** GQA, MQA, and MLA reduce KV heads. Sliding-window layers cap $T$. FP8 or INT4 KV quantization halves or quarters the bytes. Eviction methods such as StreamingLLM attention sinks and H2O trade accuracy for memory.
- **Preemption.** When the pool runs out, the scheduler either swaps blocks to CPU or drops them and recomputes them later. See [continuous batching](continuous-batching.md).
- **Block size.** Small blocks waste less memory, but the kernel does more indirection and the block tables grow.
- **Prefix-cache hit rate** depends on prompt structure. Put stable content, such as the system prompt and tools, first. Cache-aware routing across replicas matters at scale.
- **Long context.** At 128K tokens, KV can exceed the weights. Offloading the cache to CPU or SSD, or splitting it across GPUs (context parallelism), may be needed.

## Questions to ask the interviewer
- What are the model config (layers, KV heads, head size) and dtype?
- What are the expected prompt and output lengths, and the concurrency?
- Do requests share prefixes, such as system prompts, few-shot examples, or multi-turn chat?
- Single GPU or tensor-parallel? With TP, KV heads are sharded across ranks.
- Is approximate attention acceptable (KV quantization or eviction), or must outputs be exact?

## Common interview questions
- Why is prefill compute-bound and decode memory-bound?
- Compute the KV cache size for a given model, context, and batch.
- Why don't we cache queries?
- What fragmentation does PagedAttention remove, and how much memory does it save?
- How does prefix caching work, and when is it invalid? Hint: same tokens and same position, so the same RoPE angles.
- How does the KV cache interact with beam search and parallel sampling?
- What happens when the GPU runs out of KV blocks mid-generation?

## Further reading
- [Efficient Memory Management for LLM Serving with PagedAttention (Kwon et al., 2023)](https://arxiv.org/abs/2309.06180)
- [Efficiently Scaling Transformer Inference (Pope et al., 2022)](https://arxiv.org/abs/2211.05102)
- [vLLM documentation: automatic prefix caching](https://docs.vllm.ai/en/latest/design/prefix_caching.html)
- Practice: [TorchLeet kv-cache](https://github.com/Exorust/TorchLeet/tree/main/v3/llm-inference/kv-cache), [TorchLeet inference-engine](https://github.com/Exorust/TorchLeet/tree/main/v3/llm-inference/inference-engine)
