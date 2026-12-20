<a name="ml-sys"></a>

# AI System Design Interview Guide (GenAI, Agentic AI, and ML)

[← Back to all modules](../../README.md#interview-modules)

AI/ML system-design interviews now span more than classical prediction systems. A prompt may require a recommender, an LLM application, retrieval-augmented generation (RAG), a multimodal pipeline, an autonomous agent, or a platform that serves several of these workloads. The interview is not a vocabulary test. It tests whether you can turn an ambiguous product goal into a measurable, safe, reliable, and economical production system.

This is the canonical AIMLInterviews system-design guide. It puts GenAI and agentic systems first, because that is where most AI engineering loops now focus. Use the same core framework for every prompt, then take the branch that matches the system.

- **GenAI and agentic designs:** this page, plus the [Agentic AI Systems repository](https://github.com/alirezadir/Agentic-AI-Systems) for deeper case studies.
- **Classic ML designs** (recommendation, ranking, ads, search): [Classic ML System Design](./classic-ml-system-design.md).
- **Model-level concepts** behind these designs: [GenAI, LLM, and Agentic AI Fundamentals](../genai/llm-fundamentals.md).

---

## Contents

- [1. What the interview measures](#1-what-the-interview-measures)
- [2. The 12-step framework](#2-the-12-step-framework)
- [3. Choose the right system mode](#3-choose-the-right-system-mode)
- [4. Define success before components](#4-define-success-before-components)
- [5. Draw the end-to-end architecture](#5-draw-the-end-to-end-architecture)
- [6. Data, context, retrieval, and memory](#6-data-context-retrieval-and-memory)
- [7. Models, adaptation, tools, and orchestration](#7-models-adaptation-tools-and-orchestration)
- [8. Evaluation and experimentation](#8-evaluation-and-experimentation)
- [9. Serving, latency, and cost](#9-serving-latency-and-cost)
- [10. Safety, security, privacy, and reliability](#10-safety-security-privacy-and-reliability)
- [11. Observability and continuous improvement](#11-observability-and-continuous-improvement)
- [12. How to pace the interview](#12-how-to-pace-the-interview)
- [13. Common failure modes in interview answers](#13-common-failure-modes-in-interview-answers)
- [14. Practice prompts](#14-practice-prompts)
- [15. Self-review checklist](#15-self-review-checklist)
- [16. Focused study paths](#16-focused-study-paths)

## 1. What the interview measures

A strong answer demonstrates six abilities:

1. **Problem judgment** — identify the user, decision, constraints, and whether AI is needed at all.
2. **End-to-end design** — connect data and models to a product outcome rather than stopping at a model diagram.
3. **Metric judgment** — balance quality, user value, safety, latency, reliability, and cost.
4. **Technical depth** — explain the mechanisms behind retrieval, training, inference, orchestration, and evaluation.
5. **Production realism** — design for partial failure, distribution shift, misuse, rollout, rollback, and continuous improvement.
6. **Trade-off clarity** — state what you optimized, what you sacrificed, and what evidence would change the decision.

Senior and Staff candidates should also make scope cuts, quantify capacity, identify organizational ownership, and steer the discussion toward the highest risk rather than mechanically listing components.

---

## 2. The 12-step framework

Use this sequence as a map, not a script. In a 45-minute interview, establish Steps 1–4 quickly, choose two or three deep dives from Steps 5–10, and reserve time for rollout and trade-offs.

| Step | Question to answer | Output |
|---|---|---|
| 1. Scope | Who is the user and what decision or task are we improving? | Requirements and explicit non-goals |
| 2. Success | What must improve, and what must not regress? | Outcome metrics, quality metrics, guardrails, SLOs |
| 3. Constraints | What scale, latency, cost, privacy, and autonomy limits apply? | Capacity estimate and risk class |
| 4. Architecture | What is the simplest end-to-end path? | Data-flow diagram and ownership boundaries |
| 5. Data and context | What evidence, labels, documents, history, or memory does the system need? | Data contracts and freshness policy |
| 6. Intelligence | Which rules, models, retrieval, planning, or tools solve the task? | Baseline and model strategy |
| 7. Learning and indexing | How are models trained, adapted, indexed, and versioned? | Reproducible build pipeline |
| 8. Evaluation | How do we know the system and its trajectory are good? | Offline suite, release gates, and experiment plan |
| 9. Runtime | How is a request served within the latency and cost budget? | Serving or orchestration path |
| 10. Safety and reliability | What can fail or cause harm, and how is impact bounded? | Controls, fallbacks, and recovery |
| 11. Observability | How do we detect regressions and learn from production? | Traces, dashboards, feedback, and alerts |
| 12. Rollout and evolution | How do we launch, scale, and improve safely? | Staged rollout, rollback, and roadmap |

### Interview opening

Start by reducing ambiguity:

> I’ll first define the user outcome, traffic and risk assumptions, and success metrics. Then I’ll draw the simplest end-to-end architecture. I’ll go deeper on data and model choices, evaluation, serving, and failure handling, and I’ll close with rollout and the major trade-offs.

Ask only questions that change the design:

- Who are the users, and what action should the system help them take?
- Is this decision support, content generation, or an action with side effects?
- What are the traffic, data-freshness, and latency expectations?
- What errors are most costly? Is abstention or human review acceptable?
- What data, models, infrastructure, and human operations already exist?
- Which privacy, residency, regulatory, or abuse constraints apply?

If the interviewer withholds details, state reasonable assumptions and proceed.

---

## 3. Choose the right system mode

Do not default to an LLM or an agent. Choose the least complex mode that meets the product requirement.

| Need | Good starting point | Escalate when |
|---|---|---|
| Stable deterministic policy | Rules or workflow | Rules become too broad or brittle |
| Predict a score, class, or rank | Classical/deep supervised ML | Inputs or outputs require open-ended language/reasoning |
| Generate or transform content | Foundation model | Private/current knowledge or actions are needed |
| Answer from governed knowledge | RAG | A fixed retrieval/generation pass cannot complete the task |
| Execute a known sequence | Deterministic workflow with model-assisted steps | The path depends on observations at runtime |
| Select tools and adapt a plan | Bounded agent | The expected value exceeds added latency, cost, and risk |
| Interpret several media types | Multimodal encoder or multimodal model | Unimodal extraction loses necessary cross-modal context |

Autonomy should be explicit:

- **Level 0:** answer or recommend; no action.
- **Level 1:** draft an action for human approval.
- **Level 2:** execute reversible, low-risk actions within policy.
- **Level 3:** execute consequential actions only with confirmation or step-up authorization.
- **Level 4:** high autonomy in a tightly bounded, observable environment.

The model may propose an action. Deterministic policy and authorization should decide whether it is allowed.

---

## 4. Define success before components

Use a balanced scorecard. A system that improves task accuracy but doubles latency, violates policy, or becomes uneconomical has not succeeded.

| Layer | Example metrics |
|---|---|
| User/business outcome | Task completion, conversion, retention, resolution, time saved, defect reduction |
| Model/retrieval quality | Precision/recall, PR-AUC, nDCG, MRR, calibration, faithfulness, citation correctness |
| Generative quality | Instruction following, factuality, groundedness, preference win rate, style compliance |
| Agent quality | End-to-end success, valid tool-call rate, policy compliance, step efficiency, recovery rate |
| Safety | Harm rate, unsupported-claim rate, privacy leakage, unauthorized action rate, refusal quality |
| System | Availability, p50/p95/p99 latency, time to first token, time per output token, throughput |
| Economics | Cost per request, successful task, training run, indexed document, or retained user |

For every primary metric, name a counter-metric. Optimizing click-through rate may harm long-term satisfaction; optimizing containment may suppress necessary human escalations; reducing cost through a smaller model may reduce tail quality.

Set thresholds by risk and slice metrics by language, geography, device, user cohort, content type, and other relevant subpopulations. Averages conceal the failures that often matter most.

---

## 5. Draw the end-to-end architecture

Start with one clean request path and add complexity only when a requirement forces it.

### Agentic system

```text
request → auth/policy → orchestrator → model proposes next step
                                  ↘ state/checkpoints
                     tool gateway → validated tool → external system
                          ↑              ↓
                    observation ← normalized result
                                ↘ stop, ask, escalate, or continue
```

The runtime owns loop limits, budgets, retries, idempotency, permissions, and durable state. The prompt should not be the only control plane. Keep tool credentials scoped and short-lived; treat tool output as untrusted input.

### RAG or knowledge assistant

```text
sources → parse/chunk → enrich → embed/index → governed indexes
query → auth → rewrite → hybrid retrieve → rerank → context assembly
      → model generation → citation/grounding checks → response
traces + feedback → evaluation → content/index/prompt/model updates
```

Enforce document permissions during retrieval, not after generation. Treat chunking, metadata, freshness, deletion, and provenance as core design choices.

### Multimodal system

```text
text/image/audio/video → modality validation and preprocessing
                       → encoders or multimodal foundation model
                       → fusion/retrieval/generation
                       → modality-specific checks → response
```

Discuss temporal sampling, synchronization, OCR/ASR errors, large-object storage, embedding indexes, and modality-specific safety.

### Predictive or ranking system

```text
events → validation → labels/features → training → registry
   └──────────────────────────────→ online features
request → candidate generation → scoring/ranking → policy → response
response/outcome → logging → evaluation, monitoring, and retraining
```

Separate candidate generation from ranking when the corpus is large. Identify which features are batch, streaming, or request-time; how point-in-time correctness is maintained; and how training-serving skew is prevented.

---

## 6. Data, context, retrieval, and memory

### RAG data

Cover:

- connectors, parsing quality, chunk boundaries, metadata, and deduplication;
- dense versus lexical retrieval, hybrid fusion, reranking, and top-k;
- access-control filtering, tenant isolation, deletion, and data residency;
- freshness SLOs, incremental indexing, versioning, and rollback;
- citations that map generated claims back to source spans;
- abstention when evidence is missing, conflicting, stale, or unauthorized.

Retrieval quality and generation quality must be evaluated separately. A faithful answer cannot repair missing evidence, and good retrieval does not guarantee a supported answer.

### Memory

Separate:

- **working memory:** the current context and intermediate state;
- **episodic memory:** prior interactions or events;
- **semantic memory:** durable facts and preferences;
- **procedural memory:** learned instructions or reusable workflows.

Define write criteria, provenance, retention, conflict resolution, relevance ranking, user visibility, deletion, and defenses against memory poisoning. More memory is not automatically better: it increases privacy risk, context cost, and the chance of injecting stale or irrelevant information.

### Predictive ML data

Explain sources, schema, label definition, sampling, leakage controls, missing values, deduplication, bias, and the train/validation/test split. For temporal systems, split by time. For user-item systems, consider entity leakage. Log the decision context so future labels can be interpreted correctly.

Start with a non-ML or simple-model baseline. It provides a sanity check, a fallback, and evidence that added complexity earns its operational cost.

---

## 7. Models, adaptation, tools, and orchestration

### Foundation models

Choose among prompting, structured output, retrieval, fine-tuning, preference optimization, distillation, and training from scratch. Compare them on quality, data availability, latency, cost, control, and maintenance—not prestige.

Use model routing when query difficulty or risk varies. A small model may handle classification, extraction, or easy requests, while a larger model handles hard cases. Define the routing signal and fallback when it is wrong.

### Tools and agents

Every tool needs a typed contract, validation, timeouts, permissions, audit logs, and clear error semantics. Classify tools as read-only, reversible write, or consequential write. Side effects require idempotency keys, confirmation where appropriate, and reconciliation against the system of record.

Choose an orchestration pattern deliberately:

- fixed workflow for predictable tasks;
- router plus specialists for heterogeneous requests;
- planner/executor for decomposable tasks;
- event-driven state machine for long-running or interruptible work;
- multiple agents only when specialization or parallelism justifies the extra coordination, tokens, latency, and failure surface.

Define completion, maximum steps, wall-clock and token budgets, loop detection, checkpointing, cancellation, and human escalation.

### Classical/deep models

Choose the objective and baseline before the architecture. Explain why the loss matches the product decision, how imbalance and selection bias are handled, how probabilities are calibrated, and how offline gains map to online value.

For retrieval/ranking, discuss candidate generation, negative sampling, embeddings, approximate nearest-neighbor search, multi-stage ranking, and exploration. For forecasting or anomaly detection, discuss temporal leakage, seasonality, delayed labels, and thresholding.

---

## 8. Evaluation and experimentation

Evaluation should mirror real usage and release risk.

### RAG and generative systems

Evaluate at several layers:

1. ingestion and parsing correctness;
2. retrieval recall/precision and reranker quality;
3. answer correctness, relevance, groundedness, and citation support;
4. safety, privacy, and refusal behavior;
5. latency and cost;
6. user task success.

Use deterministic checks where possible, expert review for high-risk domains, and model-based judges only after calibrating them against humans. Track judge version and test for positional, verbosity, and style bias.

### Agents

A correct final answer is insufficient. Evaluate the trajectory:

- task success and partial credit;
- tool selection, argument validity, and permission compliance;
- unsupported claims after missing or failed observations;
- step count, repeated calls, tokens, latency, and cost;
- recovery from timeout, partial result, stale state, and tool failure;
- side-effect correctness, idempotency, and escalation quality.

Build scenario suites from production traces, red-team cases, past incidents, and counterfactual variations. Freeze a regression set and require all prompt, model, retrieval, tool, and policy changes to pass it.

Online rollout should progress through replay, shadow mode, internal users, small canaries, and controlled expansion. Keep an immediate rollback path.

### Predictive systems

- use representative, time-aware test sets and segment analysis;
- compare with simple and current-production baselines;
- test calibration, robustness, fairness, and sensitivity to shift;
- run ablations to prove which data and components cause the gain;
- validate online with A/B tests, guardrails, and power calculations.

---

## 9. Serving, latency, and cost

Break latency into stages rather than quoting a single number. For LLM systems, separate time to first token from time per output token. For agentic systems, include every model call, retrieval, tool call, retry, and approval wait.

Useful levers include:

- caching features, embeddings, retrieval results, prompt prefixes, or safe responses with explicit tenant scope and invalidation;
- batching, asynchronous work, streaming, and backpressure;
- smaller models, routing, quantization, distillation, and bounded context;
- continuous batching, KV-cache management, speculative decoding, and prefill/decode optimization for self-hosted LLMs;
- offline precomputation for candidates, embeddings, and expensive features;
- explicit per-request token, step, time, and dollar budgets.

Estimate capacity from peak demand, not daily averages. State approximate request rate, input/output size, concurrency, model throughput, storage growth, and headroom. The assumptions matter more than false precision.

Design graceful degradation: simpler model, reduced context, read-only mode, cached result, queued completion, or human handoff. Never report a write as successful until the system of record confirms it.

---

## 10. Safety, security, privacy, and reliability

Threat-model the full system, not only the model.

- authenticate the user and authorize each data access and action;
- apply least privilege and separate model reasoning from policy enforcement;
- validate model output before using it as code, a query, or tool input;
- treat retrieved documents, web pages, memory, and tool results as potentially malicious prompt-injection channels;
- minimize, redact, encrypt, retain, and delete sensitive data deliberately;
- isolate tenants across indexes, caches, logs, traces, and credentials;
- moderate input and output according to the product risk;
- rate-limit abuse and bound recursive or runaway execution;
- audit consequential actions and support investigation and replay.

Design for partial failure. Distinguish retryable from permanent errors, use exponential backoff with jitter, apply circuit breakers and bulkheads, and avoid retry storms. Writes need idempotency and reconciliation. Long-running agents need durable checkpoints and leases so a worker failure does not duplicate work.

Name the top three failure modes, how each is detected, how impact is contained, and how the system recovers.

---

## 11. Observability and continuous improvement

Capture enough context to reproduce a decision while respecting privacy:

- request, model/prompt/index/tool/policy versions, and experiment assignment;
- input and output metadata, retrieval provenance, tool calls, and state transitions;
- quality, safety, latency, throughput, error, saturation, and cost metrics;
- user feedback and delayed outcomes linked to the correct decision context.

For agents, use a trace that spans the entire trajectory. Logs from isolated model calls will not explain loops, incorrect tool use, stale state, or failures that emerge across turns.

Monitor data quality, feature and label drift, retrieval freshness, model quality, calibration, safety, cost, and system health. Define owners, alert thresholds, runbooks, and rollback criteria. Retraining or re-indexing should be triggered by evidence, not an arbitrary schedule alone.

---

## 12. How to pace the interview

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

Narrate priorities. If the interviewer redirects you, treat that as signal, not interruption. At the end, restate the design in one minute:

> The system optimizes [outcome] subject to [guardrails/SLOs]. The main path is [architecture]. I chose [key decisions] because [constraints]. The largest risks are [risks], bounded by [controls]. I would launch through [stages] and use [evidence] to decide the next investment.

---

## 13. Common failure modes in interview answers

- **Starting with components:** naming Kafka, a vector database, or an LLM before defining the product decision and scale.
- **LLM-by-default:** failing to justify why rules, search, or supervised ML are insufficient.
- **Model-only design:** omitting labels, feedback, release gates, operations, or the system of record.
- **One-number evaluation:** optimizing accuracy while ignoring slices, user outcomes, safety, latency, or cost.
- **Happy-path agents:** no stop condition, tool-failure behavior, durable state, permission boundary, or human escalation.
- **RAG hand-waving:** saying “use a vector database” without access control, chunking, hybrid retrieval, freshness, citations, or retrieval evaluation.
- **Prompt-as-policy:** asking the model to obey rules without deterministic enforcement around data and side effects.
- **No capacity math:** proposing a fleet or architecture without estimating peak traffic, tokens, storage, or concurrency.
- **Silent trade-offs:** choosing a sophisticated design without stating what simpler baseline it beat or what added risk it creates.

---

## 14. Practice prompts

### Agentic AI

- [Design a support agent that can answer, troubleshoot, take bounded actions, and hand off to a human](./genai/customer-support-agent.md) (worked answer).
- Design a research agent that produces a source-supported report.
- [Design a coding agent that works in a repository and submits changes](./genai/coding-agent.md) (worked answer).
- Design durable state for a multi-agent workflow that can pause and resume.
- Design evaluation for tool use, trajectory quality, and partial failure.
- Design a real-time agentic bidding system operating at very high throughput.
- Design recovery when a tool times out or returns a partial result.

### Generative AI and RAG

- Design a multi-turn assistant for ten million daily users.
- [Design an access-controlled enterprise knowledge assistant with citations](./genai/enterprise-knowledge-assistant.md) (worked answer).
- Design a model gateway that routes among hosted and self-hosted models.
- [Design a large-scale LLM inference platform with streaming and tenant SLOs](./genai/llm-inference-platform.md) (worked answer).
- Design a system that evaluates and safely releases prompt and model changes.
- Design a pipeline that fine-tunes and continuously evaluates a domain model from user feedback.

### Multimodal and generative media

- [Multimodal video search](./classic/mlsd-mm-video-search.md)
- Design image generation with prompt safety, provenance, and abuse controls.
- Design a video-understanding system for search and moderation.
- Design a low-latency voice assistant with interruption and human handoff.
- Design a document-understanding system over text, tables, diagrams, and scans.

### Classic ML, retrieval, and ranking

Worked case studies for recommendation, ranking, search, ads, and perception live in [Classic ML System Design](./classic-ml-system-design.md).

---

## 15. Self-review checklist

After a mock, score each item 0 (missing), 1 (partial), or 2 (strong):

- I converted the prompt into a user outcome and explicit non-goals.
- I defined primary metrics, counter-metrics, safety guardrails, and SLOs.
- I estimated scale and identified the dominant bottleneck.
- My architecture showed data, control, and feedback paths.
- I justified the baseline, model, retrieval, and autonomy choices.
- I separated system-level evaluation from model-level evaluation.
- I covered permissions, privacy, abuse, and consequential actions.
- I handled timeouts, partial failure, retries, idempotency, and degradation.
- I connected traces and feedback to improvement and regression testing.
- I proposed a staged rollout, rollback criteria, and clear next iteration.
- I stated at least three trade-offs and what evidence would change them.
- I went deep on mechanisms rather than repeating the high-level diagram.

A score below 16/24 indicates structural gaps. A higher score is not enough by itself: replay the answer and check whether every major claim is supported by a requirement, estimate, experiment, or explicit assumption.

---

## 16. Focused study paths

- Use the [blank system-design template](./mlsd-template.md) to practice under a timer.
- Review [metrics and evaluation](./mlsd-metrics.md) before designing release gates and experiments.
- Use the [Agentic AI Systems repository](https://github.com/alirezadir/Agentic-AI-Systems) for deeper material on LLM, RAG, agent, evaluation, safety, and runtime design.
- Review the inference topic pages ([KV cache](../genai/topics/kv-cache.md), [continuous batching](../genai/topics/continuous-batching.md), [speculative decoding](../genai/topics/speculative-decoding.md), [quantization](../genai/topics/quantization.md)) before serving deep dives.
- For classic ML follow-ups, use [Classic ML System Design](./classic-ml-system-design.md) and [ML systems at major companies](./classic/ml-companies.md).

The best preparation is repeated whiteboard practice. Choose a prompt, make assumptions explicit, complete the full framework, then redo the two weakest sections until you can explain both the mechanism and the trade-off clearly.
