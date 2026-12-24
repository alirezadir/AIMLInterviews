# LLM Inference Platform (Self-Hosted, Multi-Tenant, Streaming)

[← Back to AI System Design](../ml-system-design.md#1-worked-answers)

> Serve open-weight LLMs to many internal teams with streaming responses, per-tenant latency SLOs, and predictable cost. **Core pattern:** gateway and admission control → router (cache-aware) → engine replicas with continuous batching and paged KV cache → capacity planned separately for prefill and decode.

This is a worked answer to the practice prompt "Design a large-scale LLM inference platform with streaming and tenant SLOs". It follows the [AI System Design Formula](../ml-system-design.md#2-the-ai-system-design-formula). For the underlying techniques, see the deep dives on [KV cache](../../genai/topics/kv-cache.md), [continuous batching](../../genai/topics/continuous-batching.md), [speculative decoding](../../genai/topics/speculative-decoding.md), and [quantization](../../genai/topics/quantization.md).

## 1. Clarify the problem

- Which models? Assume one 70B-class dense model for quality (Llama-3-70B-like: 80 layers, 8 KV heads, head size 128) and one 8B-class model for cheap traffic.
- Who calls it? Internal product teams through an OpenAI-compatible API, both interactive chat and offline batch jobs.
- What matters most? Interactive tenants care about time to first token (TTFT) and time per output token (TPOT). Batch tenants care about cost and completion within hours.
- Hardware? Assume 80 GB H100-class GPUs in one region, with a fixed quarterly budget.
- Out of scope: training and fine-tuning pipelines (adapters are served, not trained here).

## 2. Requirements and scale

| Requirement | Target |
| --- | --- |
| Interactive traffic (70B) | Peak 200 requests/s, about 2,000 input and 300 output tokens each |
| SLOs (interactive) | p95 TTFT under 1 s, p95 TPOT under 50 ms (20+ tokens/s per stream) |
| Batch traffic | Large daily jobs, completed within 12 hours, preemptible |
| Availability | 99.9% for interactive |
| Isolation | One tenant's spike must not break another tenant's SLO |

**Back-of-envelope for the 70B model** (verify every number with a load test):

- **Weights.** 70B × 2 bytes (bf16) = 140 GB, so tensor parallelism across 4 GPUs (320 GB). FP8 weights halve this.
- **KV cache per token.** $2 \times 80 \text{ layers} \times 8 \text{ KV heads} \times 128 \times 2 \text{ bytes} \approx 320$ KB. With about 150 GB free for KV per replica, that is about 460K tokens, or about 200 concurrent requests at 2.3K tokens each.
- **Decode.** Peak output is 200 × 300 = 60K tokens/s. If one 4-GPU replica sustains about 2,500 output tokens/s while meeting the TPOT target, decode needs about 24 replicas (96 GPUs).
- **Prefill.** Peak input is 200 × 2,000 = 400K tokens/s at about $2 \times 70\text{B} = 1.4 \times 10^{11}$ FLOPs per token, so $5.6 \times 10^{16}$ FLOP/s. At an effective $5 \times 10^{14}$ FLOP/s per GPU, that is about 110 GPUs of prefill compute, or about half with a 50% prefix-cache hit rate.
- **Conclusion.** Prefill is a large share of the cost at this input/output ratio. That motivates prefix caching, chunked prefill, and possibly disaggregated prefill and decode pools. Add 30% headroom for failures and spikes.

## 3. Success metrics

| Layer | Metric | Counter-metric |
| --- | --- | --- |
| Tenant SLO | Goodput: share of requests meeting both TTFT and TPOT targets, per tenant | Rejected or throttled requests |
| Efficiency | Output tokens per GPU-second, cost per million tokens | SLO violations from over-packing |
| Quality | Eval score parity after any quantization or engine change | — |
| Reliability | Availability, error rate, failed streams | — |

## 4. Architecture

```text
Clients ──► API gateway: auth, tenant quotas, token-rate limits, request validation
                │
                ▼
         Admission and priority queues (interactive > batch)
                │
                ▼
         Router: model + adapter → replica choice (load, KV free space, prefix-cache affinity)
                │
     ┌──────────┼──────────────┐
     ▼          ▼              ▼
  70B pool    70B pool      8B pool       (each replica: TP=4 engine with continuous batching,
  (interactive)(batch, spot)                paged KV cache, prefix cache, LoRA adapters)
                │
                ▼
         Streaming responses (SSE) ◄── metrics, traces, usage metering
                │
         Autoscaler: scales on queue depth, KV utilization, and SLO burn rate
```

## 5. Key design choices

- **Engine.** Use a serving engine with continuous batching, paged KV cache, prefix caching, and chunked prefill (vLLM, SGLang, TensorRT-LLM, or similar). Tune the per-step token budget so one long prompt cannot stall running decodes beyond the TPOT target.
- **Routing.** Send requests that share a prefix (same system prompt, same chat session) to the same replica to raise prefix-cache hits, but fall back to least-loaded when that replica is busy. Use KV free space, not just request count, as the load signal.
- **Isolation.** Separate pools for interactive and batch so batch work never competes with interactive SLOs. Within a pool, use per-tenant token-rate limits and weighted fair queuing. Batch jobs fill idle capacity and are preempted first.
- **Disaggregated prefill and decode.** When long prompts dominate, run prefill on one pool and transfer KV to a decode pool. This removes prefill stalls from decode but adds KV transfer cost and complexity. Start without it; adopt it when measurements show prefill interference.
- **Speedups.** FP8 weights and KV cache roughly double capacity if evals show no quality loss. Speculative decoding lowers TPOT at low batch sizes but gains less at high batch sizes, so enable it per pool.
- **Adapters.** Serve many tenant LoRA adapters on one base model with multi-adapter batching, instead of one deployment per fine-tune.
- **Model routing.** Offer the 8B model as the default for simple tasks; a cheap classifier or tenant config chooses the model.

## 6. Evaluation and release

- **Quality gates.** Any change to model, quantization, engine version, or kernels runs a fixed eval suite and must match the reference within a tolerance. Check a sample of outputs for exact-match regressions at temperature 0.
- **Performance gates.** A load test replays production traffic shape (prompt and output length distributions, prefix sharing) and reports goodput at the SLO.
- **Rollout.** Canary a new engine version on a small share of traffic per pool, compare SLO and error metrics, then ramp. Keep the previous version warm for fast rollback.

## 7. Reliability

- Health checks per replica, including a tiny generation probe, since a GPU can hang without crashing.
- If a replica dies mid-stream, the client gets an error event and may retry; the gateway can retry idempotent non-streaming requests automatically.
- Model weights load from a local cache or fast object store; cold start (tens of seconds to minutes for 140 GB) sets how fast autoscaling can react, so keep warm spare replicas.
- Degrade gracefully under overload: reject early with a retry-after header, shorten `max_tokens` for best-effort tenants, or route to the smaller model, instead of letting queues grow until every request misses its SLO.

## 8. Observability and cost

Track per pool and per tenant: queue time, TTFT, TPOT, goodput, batch size, KV utilization, prefix-cache hit rate, preemptions, and GPU utilization. Meter input, cached-input, and output tokens per tenant for chargeback, since cached prefill is much cheaper to serve.

## Follow-up questions

- A tenant sends 100K-token prompts. What breaks, and what would you change?
- How would you support structured output (JSON schema) and tool calling in the engine?
- How do you decide between more replicas, FP8 quantization, and speculative decoding to hit a TPOT target?
- How would you serve a mixture-of-experts model instead of a dense one?
- How do you price cached versus uncached input tokens for internal chargeback?
