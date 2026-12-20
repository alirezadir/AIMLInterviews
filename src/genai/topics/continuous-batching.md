# Continuous Batching and LLM Serving Schedulers

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> Continuous (in-flight) batching schedules work one decode iteration at a time instead of one request at a time. It is the main reason vLLM, SGLang, TGI, and TensorRT-LLM reach high throughput, and it is a standard LLM-serving design question.

## What it is
With **static batching**, a server collects $B$ requests, runs them together, and returns only when the longest one finishes. Short requests sit idle as padding, and new arrivals wait for the whole batch. **Continuous batching** (iteration-level scheduling, from Orca) re-forms the batch at every decode step. Finished sequences leave right away, and waiting requests join as soon as memory allows.

Because requests are at different lengths, the engine flattens all active tokens into one ragged batch. Linear layers run on the concatenated tokens. Attention runs per sequence using each request's own KV cache, usually paged.

## The algorithm
**Scheduler state:** a `waiting` queue, a `running` set, an optional `swapped` or `preempted` set, and a KV block manager (see [KV cache](kv-cache.md)).

At each engine step:
1. **Retire.** Remove sequences that hit EOS, a stop string, or `max_tokens`, and free their KV blocks.
2. **Admit.** While the token budget (for example `max_num_batched_tokens`), the sequence cap, and the free KV blocks allow, move requests from `waiting` to `running` in policy order (FCFS or priority). Reserve blocks for their prompt.
3. **Build the batch.** Running decodes contribute 1 token each. New requests contribute their prompt tokens. With **chunked prefill**, a long prompt is split into chunks that fit the leftover token budget, so prefill and decode share one forward pass.
4. **Forward.** Run one model step over the flattened tokens with per-sequence attention metadata.
5. **Sample** the next token for every sequence that finished its prefill, and append it.
6. **Preempt if needed.** If a running sequence cannot get a new KV block, evict the lowest-priority sequence, either swapping its KV to CPU or dropping it to recompute later, and re-queue it.

**Latency metrics:**
- **TTFT** (time to first token) is queueing time plus prefill time.
- **TPOT or ITL** (time per output token, or inter-token latency) is the decode step time.
- **E2E latency** is $\text{TTFT} + (n_{\text{out}} - 1)\cdot\text{TPOT}$.
- **Throughput** is output tokens per second across all requests. **Goodput** counts only requests that meet the SLOs.

**Throughput versus latency.** A larger batch amortizes weight reads, which raises throughput, but each step takes longer, which raises TPOT. Decode step time stays nearly flat until the batch becomes compute-bound. Past that point latency grows linearly. A long prefill admitted into the batch stalls every running decode for that step. Chunked prefill caps this stall.

**Disaggregated prefill and decode.** Prefill (compute-bound) and decode (bandwidth-bound) interfere when they share GPUs. Disaggregated serving (DistServe, Splitwise, Mooncake, and NVIDIA Dynamo and llm-d in production) runs them on separate GPU pools. The prefill pool sends the KV cache to the decode pool over NVLink or RDMA. Each pool is then sized and parallelized independently for its own SLO, TTFT or TPOT. The cost is KV transfer bandwidth and a more complex system.

## What you should be able to write
- A `Request` object and a `ContinuousBatchScheduler` with `add_request`, `step`, and eviction on EOS or max length (AIC-LLM-016).
- The admission check against the KV-block budget, using the memory formula from AIC-LLM-019.
- A simulation that compares static and continuous batching in tokens per second and per-request latency.
- Back-of-envelope sizing: given HBM, weights, and KV per token, find the max concurrent sequences.

## Key trade-offs and focus points
- **Token budget per step.** A larger budget gives higher throughput but worse TPOT tail latency. Tune it per SLO.
- **Chunk size for chunked prefill.** Small chunks give smooth TPOT but slightly worse prefill efficiency and higher TTFT for long prompts.
- **Preemption policy.** Recomputation costs FLOPs, while swapping costs PCIe bandwidth. Recompute is usually better for short contexts.
- **Fairness.** FCFS can starve requests behind very long prompts. Priority and SLO-aware scheduling help.
- **Interactions.** Prefix caching (skip shared prefill), speculative decoding (which helps less at large batches), and CUDA graphs (which need bucketed batch shapes).
- **Load balancing across replicas** should be KV-cache-aware and prefix-aware, not plain round-robin.

## Questions to ask the interviewer
- What are the latency SLOs (TTFT and TPOT targets, P50 or P99) versus throughput or cost goals?
- What is the prompt and output length distribution, and how bursty is traffic?
- How much do requests share prefixes (chat history, system prompt, RAG context)?
- What hardware and model size are we using, and is tensor or pipeline parallelism involved?
- Are there priority classes, such as interactive versus batch jobs?

## Common interview questions
- Why does static batching waste GPU time for LLMs but not for CNN inference?
- Walk through one scheduler iteration with prefill and decode requests mixed.
- What is chunked prefill, and what problem does it solve?
- Define TTFT and TPOT. Which one does a larger batch hurt?
- When would you disaggregate prefill and decode?
- What happens when KV memory runs out mid-generation?
- How would you estimate the max throughput of a single H100 serving a 70B model?

## Further reading
- [Orca: A Distributed Serving System for Transformer-Based Generative Models (Yu et al., OSDI 2022)](https://www.usenix.org/conference/osdi22/presentation/yu)
- [Sarathi-Serve: chunked prefill (Agrawal et al., 2024)](https://arxiv.org/abs/2403.02310)
- [DistServe: disaggregated prefill and decoding (Zhong et al., 2024)](https://arxiv.org/abs/2401.09670)
- Practice: [TorchLeet continuous-batching](https://github.com/Exorust/TorchLeet/tree/main/v3/llm-inference/continuous-batching)
