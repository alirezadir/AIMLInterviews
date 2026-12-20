# Modern AI/ML System Design Practice Template

[← Back to AI System Design](./ml-system-design.md)

Use this worksheet with the [canonical system-design guide](./ml-system-design.md). Fill it under a 45-minute timer; skip sections that do not apply, but state why.

## 1. Scope

- User and problem:
- Decision, prediction, generation, or action:
- Functional requirements:
- Non-functional requirements:
- Explicit non-goals:
- Assumptions:
- Why AI/ML is needed; simplest non-ML baseline:

## 2. Success

- User/business outcome:
- Offline quality metrics:
- Online metrics:
- Counter-metrics and safety guardrails:
- Availability and latency SLOs:
- Cost budget:

## 3. Constraints and scale

- Peak requests or events per second:
- Input/output size and concurrency:
- Data freshness and storage growth:
- Privacy, security, residency, and compliance:
- System mode and autonomy level:
- Back-of-envelope capacity estimate:

## 4. High-level architecture

- Draw the end-to-end data and request flow.
- Mark online versus offline components.
- Mark systems of record, trust boundaries, and human handoffs.
- Identify the dominant latency, quality, cost, and reliability risks.

## 5. Data and context

- Sources, schemas, validation, and ownership:
- Labels/supervision and leakage controls:
- Sampling, splits, bias, and coverage:
- Features or retrieved context:
- Chunking, indexing, freshness, deletion, and access control if using RAG:
- Conversation state or memory policy if applicable:

## 6. Intelligence strategy

- Rules and simple baseline:
- Candidate models or algorithms:
- Prompting, structured output, retrieval, fine-tuning, or preference optimization:
- Model-routing criteria and fallback:
- Tool contracts, permissions, and side-effect classes if using agents:
- Chosen approach, trade-offs, and evidence that would reverse the choice:

## 7. Training, adaptation, and indexing

- Dataset construction and versioning:
- Objective/loss and optimization:
- Training or fine-tuning infrastructure:
- Hyperparameter selection and ablations:
- Index or embedding build pipeline:
- Registry, lineage, reproducibility, and rollback:

## 8. Evaluation and experimentation

- Component tests:
- End-to-end scenario set:
- Slice, robustness, fairness, and safety evaluation:
- Retrieval and generative evaluation if applicable:
- Trajectory and tool-use evaluation if applicable:
- Release gates:
- A/B test or shadow-mode plan:

## 9. Runtime and serving

- Online request path:
- Batch, streaming, synchronous, or asynchronous execution:
- Latency budget by stage:
- Caching, batching, routing, and precomputation:
- Agent stop conditions, budgets, checkpoints, and cancellation:
- Graceful degradation:

## 10. Safety, security, and reliability

- Top three failure or harm modes:
- Authentication, authorization, least privilege, and tenant isolation:
- Prompt-injection and untrusted-input controls:
- Timeouts, retries, circuit breakers, and backpressure:
- Idempotency and reconciliation for side effects:
- Human approval or escalation:

## 11. Observability and feedback

- Logs, metrics, traces, and version metadata:
- Quality, safety, latency, saturation, error, and cost dashboards:
- Drift, freshness, and regression alerts:
- User feedback and delayed outcome capture:
- Owners, runbooks, and investigation workflow:

## 12. Rollout and evolution

- Offline replay and shadow mode:
- Canary stages and exposure limits:
- Rollback triggers and mechanism:
- Capacity and cost scaling plan:
- Feedback/retraining/re-indexing loop:
- Next iteration and unresolved uncertainty:

## One-minute close

> The system optimizes [outcome] subject to [guardrails/SLOs]. The main path is [architecture]. I chose [key decisions] because [constraints]. The largest risks are [risks], bounded by [controls]. I would launch through [stages] and use [evidence] to decide the next investment.
