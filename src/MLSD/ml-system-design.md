<a name="ml-sys"></a>

# AI System Design (GenAI, Agentic AI, and ML)

[← Back to all modules](../../README.md#interview-modules)

AI system design rounds ask you to design an LLM application, a RAG assistant, an agent, a multimodal pipeline, or the platform that serves them. The bar is the same as in classic ML system design: turn an open-ended product goal into a production system that is measurable, safe, reliable, and affordable. This page gives you a formula to follow, worked answers to learn from, and a question bank to practice on.

- **Classic ML designs** (recommendation, ranking, ads, search, perception): [Classic ML System Design](./classic-ml-system-design.md), with the 9-step ML system design formula and 11 case studies.
- **Concepts behind the designs:** [GenAI, LLM, and Agentic AI Fundamentals](../genai/llm-fundamentals.md) and its deep-dive pages.

## Contents

| | |
| --- | --- |
| 1. | [Worked answers](#1-worked-answers) |
| 2. | [The AI System Design Formula](#2-the-ai-system-design-formula) |
| 3. | [Architecture patterns](#3-architecture-patterns) |
| 4. | [How to pace the interview](#4-how-to-pace-the-interview) |
| 5. | [Question bank](#5-question-bank) |
| 6. | [AI system design topics](#6-ai-system-design-topics) |
| 7. | [Common mistakes and self-review](#7-common-mistakes-and-self-review) |
| 8. | [More resources](#8-more-resources) |

## 1. Worked answers

Each answer follows the formula below, with capacity math, metrics, an architecture diagram, evaluation, safety, and follow-up questions.

| Question | Pattern | Deep dives used |
| --- | --- | --- |
| [Enterprise knowledge assistant with permissions and citations](./genai/enterprise-knowledge-assistant.md) | RAG | [RAG](../genai/topics/rag.md), [LLM evaluation](../genai/topics/llm-evaluation.md) |
| [Customer support agent with bounded actions and human handoff](./genai/customer-support-agent.md) | Workflow + agent | [Agents and tool use](../genai/topics/agents-tool-use.md), [prompt injection](../genai/topics/prompt-injection.md) |
| [Coding agent that opens pull requests](./genai/coding-agent.md) | Sandboxed agent | [Agents and tool use](../genai/topics/agents-tool-use.md), [LLM evaluation](../genai/topics/llm-evaluation.md) |
| [Multi-tenant LLM inference platform](./genai/llm-inference-platform.md) | LLM serving | [KV cache](../genai/topics/kv-cache.md), [continuous batching](../genai/topics/continuous-batching.md), [quantization](../genai/topics/quantization.md) |
| [Multimodal video search](./classic/mlsd-mm-video-search.md) | Multimodal retrieval | [Modeling building blocks](./classic/mlsd-modeling-popular-archs.md) |

For recommendation, ranking, ads, search, and perception answers, see the [classic case studies](./classic-ml-system-design.md#case-studies).

<a name="2-the-12-step-framework"></a>

## 2. The AI System Design Formula

Use these nine steps for any AI design prompt. They mirror the classic 9-step ML system design formula on the [Classic ML System Design](./classic-ml-system-design.md) page, with the questions that LLM, RAG, and agent systems add. Practice with the [template](./mlsd-template.md).

| | |
| --- | --- |
| Step 1 | [Problem Formulation](#step-1-problem-formulation) |
| Step 2 | [Metrics](#step-2-metrics) |
| Step 3 | [Architecture (MVP)](#step-3-architecture-mvp) |
| Step 4 | [Data, Context, and Memory](#step-4-data-context-and-memory) |
| Step 5 | [Models, Adaptation, and Tools](#step-5-models-adaptation-and-tools) |
| Step 6 | [Evaluation](#step-6-evaluation) |
| Step 7 | [Serving, Latency, and Cost](#step-7-serving-latency-and-cost) |
| Step 8 | [Safety, Security, and Reliability](#step-8-safety-security-and-reliability) |
| Step 9 | [Rollout, Monitoring, and Updates](#step-9-rollout-monitoring-and-updates) |

Be flexible: settle steps 1 to 3 quickly, then spend most of the time on the two or three steps where this system is riskiest.

### Step 1. Problem Formulation

- Clarifying questions
  - Who is the user, and what task or decision are we improving?
  - Answer only, draft for approval, or take actions with side effects?
  - What does a wrong answer cost? Is "I don't know" or a human handoff acceptable?
  - Traffic, data size and freshness, latency expectations
  - Privacy, residency, and compliance constraints
- Requirements
  - Functional: what the system must do, and explicit non-goals
  - Non-functional: latency (time to first token, end to end), availability, scale, cost per request
- Do we need an LLM? Pick the simplest mode that works:

| Need | Start with | Move up when |
| --- | --- | --- |
| Fixed policy | Rules or a workflow | Rules become brittle |
| Predict a score, class, or rank | Classic ML | Inputs or outputs need open-ended language |
| Generate or transform content | Prompted foundation model | Private or fresh knowledge is needed |
| Answer from private documents | RAG | One retrieval pass cannot finish the task |
| Known multi-step task | Workflow with LLM steps | The path depends on what each step finds |
| Open-ended multi-step task | Bounded agent | The value beats the extra latency, cost, and risk |

- Autonomy level (state it explicitly)
  - 0: answer or recommend only
  - 1: draft an action for human approval
  - 2: take reversible, low-risk actions within policy
  - 3: take consequential actions only with confirmation or step-up authorization
- Capacity estimate: peak requests per second, tokens per request (input and output), tokens per day, storage, concurrency

<a name="4-define-success-before-components"></a>

### Step 2. Metrics

- Outcome: task success, resolution rate, time saved, conversion, retention
- Retrieval: recall@k, precision@k, MRR, nDCG
- Generation: correctness, faithfulness (groundedness), answer relevance, citation correctness, pairwise win rate
- Agent: end-to-end success, valid tool-call rate, steps and cost per success, recovery rate, escalation quality
- Safety: harmful-output rate, privacy leaks, unauthorized actions, over-refusal
- System: availability, p50/p95/p99 latency, time to first token (TTFT), time per output token (TPOT), throughput
- Cost: cost per request, per successful task, per million tokens
- Counter-metrics: name one for each primary metric (for example, containment vs. needed escalations, CTR vs. satisfaction)
- Slice by language, user segment, content type, and risk level

See [metrics for AI system design](./mlsd-metrics.md) for definitions.

### Step 3. Architecture (MVP)

- Draw the simplest end-to-end request path first: client → gateway (auth, limits) → orchestration → models, retrieval, tools → checks → response
- Mark online vs. offline components (indexing, evaluation, training)
- Mark trust boundaries: where untrusted text enters, where data leaves, where side effects happen
- Mark systems of record and human handoffs
- Use the matching [architecture pattern](#3-architecture-patterns) and name the riskiest component

### Step 4. Data, Context, and Memory

- Knowledge sources: connectors, parsing quality, metadata, deduplication
- Indexing: chunking (size, overlap, structure-aware), embeddings, lexical index, versioning
- Retrieval: dense, lexical, hybrid fusion, reranking, top-k, query rewriting
- Permissions: filter by the caller's access inside retrieval, tenant isolation, deletion
- Freshness: incremental indexing, re-embedding on model change, rollback
- Context assembly: what goes in the window and in what order, token budget, summarization
- Memory
  - Working (current context), episodic (past interactions), semantic (facts and preferences), procedural (learned workflows)
  - Write rules, provenance, retention, user visibility, deletion, poisoning defenses
- Training and evaluation data: labels from feedback, human review, or LLM judges; leakage; time-based splits
- Deep dive: [RAG](../genai/topics/rag.md)

### Step 5. Models, Adaptation, and Tools

- Model choice: hosted API vs. self-hosted open weights; quality, latency, cost, data control
- Adaptation ladder: prompting → structured output → RAG → fine-tuning (SFT, LoRA) → preference tuning (DPO) → distillation
- Routing: small model for easy or low-risk requests, large model for hard ones; define the routing signal and fallback
- Tools
  - Typed schema, validation, timeouts, scoped credentials, audit logs
  - Read-only vs. reversible write vs. consequential write
  - Idempotency keys for writes; never report success before the system of record confirms
- Orchestration: fixed workflow, router plus specialists, planner and executor, event-driven state machine, multi-agent only when it pays off
- Agent limits: max steps, token and time budgets, loop detection, checkpoints, cancellation, human escalation
- Classic models inside the system (rankers, classifiers, embeddings): objective, labels, calibration
- Deep dives: [agents and tool use](../genai/topics/agents-tool-use.md), [LoRA](../genai/topics/lora.md), [DPO](../genai/topics/dpo.md), [distillation](../genai/topics/distillation.md)

### Step 6. Evaluation

- Offline
  - Golden set from real traffic: common cases, hard cases, past failures, unanswerable questions
  - Programmatic checks first (tests, schema validity, exact match), then calibrated LLM judges, then human review for high-risk slices
  - Evaluate components separately (retrieval, tool selection, generation) and end to end
  - Agents: score the whole trajectory and the final state, not only the final message
  - Red-team and prompt-injection suites
- Release gates: every prompt, model, index, tool, or policy change runs the regression suite
- Online: shadow mode, internal users, canary, A/B test with guardrails, user feedback
- Deep dive: [LLM evaluation](../genai/topics/llm-evaluation.md)

### Step 7. Serving, Latency, and Cost

- Latency budget per stage: retrieval, reranking, each model call, each tool call, approvals
- Streaming for perceived latency; TTFT vs. TPOT
- Caching: prompt prefixes, retrieval results, embeddings, safe full responses (scoped by tenant and permissions)
- Self-hosted serving: continuous batching, paged KV cache, quantization, speculative decoding, prefill/decode split
- Cost levers: smaller models, routing, shorter context, batch APIs for offline work, per-request token and dollar budgets
- Graceful degradation: smaller model, reduced context, cached answer, search results instead of an answer, human handoff
- Deep dives: [KV cache](../genai/topics/kv-cache.md), [continuous batching](../genai/topics/continuous-batching.md), [speculative decoding](../genai/topics/speculative-decoding.md), [quantization](../genai/topics/quantization.md)

### Step 8. Safety, Security, and Reliability

- Authenticate users; authorize every data access and action in code, not in the prompt
- Treat retrieved documents, web pages, memory, and tool results as untrusted (prompt injection)
- Validate model output before it becomes code, a query, or a tool call
- Block exfiltration paths: links, images, outbound network
- PII: minimize, redact, encrypt, retain, and delete deliberately
- Input and output moderation matched to the product's risk
- Reliability: retries with backoff and jitter, circuit breakers, idempotent writes, durable checkpoints for long-running agents
- Name the top three failure modes, how each is detected, contained, and recovered
- Deep dive: [prompt injection and guardrails](../genai/topics/prompt-injection.md)

### Step 9. Rollout, Monitoring, and Updates

- Rollout: offline gates → shadow → internal users → canary → staged ramp, with instant rollback
- Tracing: one trace per request or agent trajectory, with model, prompt, index, tool, and policy versions
- Monitoring: quality (judge scores, feedback), retrieval hit rate, safety events, latency, cost, errors, drift
- Feedback loop: low-rated answers, handoffs, and incidents → labeling → golden set and fine-tuning data
- Updates: model upgrades and re-indexing triggered by evidence, each through the same release gates

<a name="5-draw-the-end-to-end-architecture"></a>

## 3. Architecture patterns

### RAG or knowledge assistant

```text
sources → parse/chunk → enrich → embed/index → governed indexes
query → auth → rewrite → hybrid retrieve → rerank → context assembly
      → model generation → citation/grounding checks → response
traces + feedback → evaluation → content/index/prompt/model updates
```

Enforce document permissions during retrieval, not after generation. Worked answer: [enterprise knowledge assistant](./genai/enterprise-knowledge-assistant.md).

### Agentic system

```text
request → auth/policy → orchestrator → model proposes next step
                                  ↘ state/checkpoints
                     tool gateway → validated tool → external system
                          ↑              ↓
                    observation ← normalized result
                                ↘ stop, ask, escalate, or continue
```

The runtime, not the prompt, owns loop limits, budgets, retries, idempotency, permissions, and state. Worked answers: [support agent](./genai/customer-support-agent.md), [coding agent](./genai/coding-agent.md).

### Multimodal system

```text
text/image/audio/video → validation and preprocessing
                       → encoders or a multimodal foundation model
                       → fusion / retrieval / generation
                       → modality-specific checks → response
```

Discuss frame sampling, synchronization, OCR and ASR errors, large-object storage, and modality-specific safety. Worked answer: [multimodal video search](./classic/mlsd-mm-video-search.md).

### LLM serving platform

```text
clients → gateway (auth, quotas) → admission + priority queues
        → router (model, adapter, prefix-cache affinity)
        → engine replicas (continuous batching, paged KV cache)
        → streaming response; metrics, metering, autoscaling
```

Plan prefill and decode capacity separately. Worked answer: [LLM inference platform](./genai/llm-inference-platform.md).

### Predictive or ranking system

```text
events → validation → labels/features → training → registry
   └──────────────────────────────→ online features
request → candidate generation → ranking → policy → response
outcome → logging → evaluation, monitoring, and retraining
```

See the [classic case studies](./classic-ml-system-design.md#case-studies).

<a name="12-how-to-pace-the-interview"></a>

## 4. How to pace the interview

![Pacing from interview start to end: clarify, metrics and scale, architecture, two or three deep dives, evaluation and safety, scaling and rollout, then the close. Block widths show the rough share of time.](../imgs/ai-sd-pacing-bar.png)

| Phase | Focus |
|---|---|
| 1 | Clarify user, task, scope, risk, and assumptions |
| 2 | Define metrics, SLOs, counter-metrics, and scale |
| 3 | Draw the end-to-end architecture and request path |
| 4 | Deep-dive into two or three highest-risk areas |
| 5 | Evaluation, experimentation, safety, and failure handling |
| 6 | Scaling, latency, cost, observability, and rollout |
| 7 | Summarize trade-offs, risks, and next iteration |

Block widths show the rough share of time; the same split works for 45- and 60-minute rounds.

Open by saying how you will spend the time:

> I'll first define the user outcome, traffic and risk assumptions, and success metrics. Then I'll draw the simplest end-to-end architecture, go deep on the riskiest parts, and close with rollout and trade-offs.

If the interviewer redirects you, treat it as a signal, not an interruption. Close with a one-minute summary:

> The system optimizes [outcome] subject to [guardrails and SLOs]. The main path is [architecture]. I chose [key decisions] because [constraints]. The largest risks are [risks], bounded by [controls]. I would launch through [stages] and use [evidence] to decide the next investment.

<a name="14-practice-prompts"></a>

## 5. Question bank

✅ marks a question with a worked answer.

### Generative AI and RAG

- ✅ [Design an access-controlled enterprise knowledge assistant with citations](./genai/enterprise-knowledge-assistant.md)
- ✅ [Design a large-scale LLM inference platform with streaming and tenant SLOs](./genai/llm-inference-platform.md)
- Design RAG document Q&A ("chat with your docs") for a small company, then scale it to 10M documents.
- Design a multi-turn assistant for ten million daily users.
- Design a model gateway that routes among hosted and self-hosted models.
- Design a system that evaluates and safely releases prompt and model changes.
- Design a pipeline that fine-tunes and continuously evaluates a domain model from user feedback.
- Design content generation or summarization at scale, with safety filtering.
- Design an LLM-based recommendation or personalization feature (LLM as ranker or feature generator).

### Agentic AI

- ✅ [Design a support agent that can answer, troubleshoot, take bounded actions, and hand off to a human](./genai/customer-support-agent.md)
- ✅ [Design a coding agent that works in a repository and submits changes](./genai/coding-agent.md)
- Design a research agent that produces a source-supported report.
- Design durable state for a multi-agent workflow that can pause and resume.
- Design evaluation for tool use, trajectory quality, and partial failure.
- Design recovery when a tool times out or returns a partial result.
- Design a real-time agentic bidding system operating at very high throughput.

### Multimodal and generative media

- ✅ [Design multimodal video search](./classic/mlsd-mm-video-search.md)
- Design image generation with prompt safety, provenance, and abuse controls.
- Design a video-understanding system for search and moderation.
- Design a low-latency voice assistant with interruption and human handoff.
- Design a document-understanding system over text, tables, diagrams, and scans.

### Classic ML

Recommendation, search, ranking, ads, and perception questions, with answers, are in [Classic ML System Design](./classic-ml-system-design.md).

## 6. AI system design topics

These topics come up again and again, either as the core of a question or as a deep dive. Interviewers tend to care more about evaluation, cost, latency, guardrails, and monitoring than about the architecture diagram, and they want to hear where the LLM fits and where deterministic code should take over.

- **Knowledge strategy** (key trade-off): RAG vs. fine-tuning vs. long context vs. tools and memory
  - RAG when knowledge is large, changing, private, or needs citations; fine-tune for behavior, format, or domain style; long context for whole-document reasoning; combine in practice (instruction-tuned base + light LoRA + RAG)
- **RAG pipeline** ([deep dive](../genai/topics/rag.md))
  - Ingestion: chunking (size, overlap, structure-aware), embedding model, vector index (HNSW, IVF-PQ)
  - Retrieval: dense vs. hybrid (dense + BM25), metadata and permission filters, cross-encoder reranking, query rewriting and HyDE
  - Generation: grounded prompt, citations, context budgeting, "no answer" handling
  - Advanced: multi-hop and agentic RAG, GraphRAG, prompt, embedding, and semantic caches
- **Agentic systems** ([deep dive](../genai/topics/agents-tool-use.md))
  - Planning (ReAct, plan-and-execute), tool calling, MCP, memory, multi-agent orchestration
  - Failure modes: loops, invalid or hallucinated tool calls, error recovery, human in the loop
- **Serving and scaling**: inference API design, KV cache, continuous batching, quantization, speculative decoding, model routing, self-host vs. API
- **Reliability**: rate limits, retries, timeouts, idempotency, fallbacks, queues, circuit breakers, graceful degradation
- **Guardrails and safety** ([deep dive](../genai/topics/prompt-injection.md)): input and output filtering, prompt injection and jailbreaks, PII redaction, grounding checks, moderation, refusal handling
- **Evaluation** ([deep dive](../genai/topics/llm-evaluation.md)): golden sets, LLM-as-judge, pairwise win rate, the RAG triad (faithfulness, answer relevance, context relevance), retrieval metrics, offline eval + online A/B + regression tests before shipping
- **Cost and latency**: token accounting, prompt and context optimization, caching, batching, streaming (TTFT vs. total latency), small-model routing
- **Monitoring**: quality drift, hallucination rate, retrieval hit rate, latency and cost per request, user feedback loops, per-step traces for agents

## 7. Common mistakes and self-review

**Common mistakes**

- Naming components (a vector database, Kafka, an LLM) before defining the task, metrics, and scale.
- Using an LLM or an agent without saying why rules, search, or classic ML are not enough.
- "Use a vector database" without chunking, hybrid retrieval, permissions, freshness, citations, or retrieval evaluation.
- Agents with no stop condition, failure handling, permission boundary, or human escalation.
- Relying on the prompt to enforce policy instead of code.
- One-number evaluation, or no capacity math at all.
- Choosing a complex design without naming the simpler baseline it beats.

**Self-review after a mock.** Score each item 0 (missing), 1 (partial), or 2 (strong). Below 16 of 24 means structural gaps.

1. Turned the prompt into a user outcome with explicit non-goals.
2. Defined primary metrics, counter-metrics, safety guardrails, and SLOs.
3. Estimated scale and found the dominant bottleneck.
4. Showed data, control, and feedback paths in the architecture.
5. Justified the system mode, model, retrieval, and autonomy level.
6. Separated component evaluation from end-to-end evaluation.
7. Covered permissions, privacy, abuse, and consequential actions.
8. Handled timeouts, partial failure, retries, idempotency, and degradation.
9. Connected traces and feedback to improvement and regression tests.
10. Proposed a staged rollout with rollback criteria.
11. Stated at least three trade-offs and what evidence would change them.
12. Went deep on mechanisms instead of repeating the diagram.

## 8. More resources

- [Blank system design template](./mlsd-template.md) to practice under a timer
- [Metrics for AI system design](./mlsd-metrics.md)
- [Agentic AI Systems repository](https://github.com/alirezadir/Agentic-AI-Systems) for deeper agent, RAG, evaluation, and runtime material
- [ML systems at major companies](./classic/ml-companies.md) for real-world references
- [Building effective agents (Anthropic)](https://www.anthropic.com/engineering/building-effective-agents)
