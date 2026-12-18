<a name="depth"></a>

# ML Depth Interview Prep: Project Deep Dive

[← Back to all modules](../README.md#interview-modules)

ML Depth interviews test whether you genuinely understand the machine-learning work represented on your resume. The conversation usually begins with a broad project overview, then follows one decision at a time into data, modeling, experimentation, implementation, production behavior, and failure modes.

The interviewer may continue until you reach the edge of your knowledge. That is intentional. Reaching a boundary is not automatically a failure; reaching it too early, bluffing, or being unable to reason beyond memorized talking points is the concern.

This round is inherently resume- and project-specific. This guide gives you a repeatable way to reconstruct your projects, expose weak areas before the interview, and practice progressively deeper technical follow-ups.

---

## Contents

- [1. What the interview measures](#1-what-the-interview-measures)
- [2. Typical 45–60 minute flow](#2-typical-4560-minute-flow)
- [3. Select the right project](#3-select-the-right-project)
- [4. Build a project evidence dossier](#4-build-a-project-evidence-dossier)
- [5. The two-minute opening: PROBE](#5-the-two-minute-opening-probe)
- [6. The five-level depth ladder](#6-the-five-level-depth-ladder)
- [7. Core project question bank](#7-core-project-question-bank)
- [8. Specialized probe tracks](#8-specialized-probe-tracks)
- [9. When you reach your boundary](#9-when-you-reach-your-boundary)
- [10. Common failure modes](#10-common-failure-modes)
- [11. Practice formats](#11-practice-formats)
- [12. Seven-day preparation plan](#12-seven-day-preparation-plan)
- [13. Self-scorecard](#13-self-scorecard)
- [14. Final checklist](#14-final-checklist)

## 1. What the interview measures

1. **Problem judgment** — what mattered, why ML was appropriate, and which constraints shaped the work.
2. **Technical ownership** — which decisions and implementation were yours.
3. **Mechanistic depth** — data, objective, model, optimization, metrics, and system behavior below the architecture diagram.
4. **Experimental rigor** — baselines, ablations, validation, online tests, error analysis, and the evidence behind a decision.
5. **Production realism** — traffic, shift, latency, cost, monitoring, safety, and failure.
6. **Honest reasoning** — knowing your boundary and reasoning from explicit assumptions without inventing facts.

ML Breadth asks whether you can reason across many topics. ML Depth asks whether one project can survive repeated technical drill-down.

---

## 2. Typical 45–60 minute flow

| Time | Stage | What to demonstrate |
|---|---|---|
| 0–5 min | Selection and overview | Crisp problem, role, approach, and quantified outcome |
| 5–15 min | Problem, constraints, data | Why it mattered; source, labels, leakage, bias, and baseline |
| 15–30 min | Modeling and decisions | Objective, architecture, training, alternatives, and ablations |
| 30–42 min | Evaluation and debugging | Metrics, slices, experiments, error analysis, and validity |
| 42–52 min | Production and scale | Serving, latency, cost, reliability, drift, safety, and rollback |
| 52–60 min | Counterfactuals | What you would change, 10× scale, and remaining uncertainty |

The interview rarely follows these stages cleanly. One sentence may trigger a 20-minute branch. Everything you mention is an invitation to probe, so do not add tools, metrics, or claims you cannot defend.

---

## 3. Select the right project

Prepare one primary project and one backup. Score each from 0–2:

| Dimension | 0 | 1 | 2 |
|---|---|---|---|
| Ownership | Mostly observed | Implemented a component | Made consequential decisions end to end |
| Technical depth | Thin application layer | Some modeling or systems depth | Several defensible layers of depth |
| Evidence | No reliable outcome | Offline or qualitative evidence | Offline plus production/business evidence |
| Failure story | None | Minor debugging | Important failure, diagnosis, and correction |
| Target relevance | Weak | Transferable | Directly relevant |
| Recall and permission | Cannot discuss details | Some gaps | Can explain mechanics and numbers safely |

Prefer ownership, evidence, failure analysis, and relevance—not merely the newest or most impressive model.

Avoid a project if you cannot explain the data and labels, separate your work from the team's, support the main impact claim, or discuss the mechanics without violating confidentiality.

---

## 4. Build a project evidence dossier

### Project identity

- Resume bullet exactly as written:
- Dates, duration, team, and your role:
- User or business problem:
- Why ML was appropriate:
- Strongest non-ML baseline:
- Final outcome and remaining limitation:

### Numbers to memorize

Use exact values or defensible ranges; do not invent precision.

| Category | Before | After | How measured |
|---|---:|---:|---|
| Primary quality metric | | | |
| Business or user metric | | | |
| Median / p95 / p99 latency | | | |
| Throughput or traffic | | | |
| Cost per request, task, or run | | | |
| Data size and coverage | | | |
| Reliability or safety metric | | | |

Also know the team size, timeline, model size, experiment sample size, and the largest source of uncertainty in the result.

### Architecture from memory

Draw the complete path without slides:

```text
source → collection/validation → labels/supervision → preparation
       → training/indexing → evaluation/release gate → serving/orchestration
       → product outcome → logging/monitoring/feedback
```

For every box, know the input, output, owner, constraint, likely failure, monitoring signal, and fallback.

### Decision ledger

Prepare at least three decisions:

| Decision | Alternatives | Deciding constraint | Evidence | What would reverse it? |
|---|---|---|---|---|
| | | | | |
| | | | | |
| | | | | |

“It performed best” is incomplete. Explain which metric, on which data, under which cost and latency constraints, and whether the difference was meaningful.

### Failure ledger

For at least two failures, prepare: observation → detection → hypotheses → diagnostic evidence → root cause → fix → prevention. One should be technical; the other may involve evaluation, production, ownership, or requirements.

---

## 5. The two-minute opening: PROBE

1. **Problem** — who had what measurable problem?
2. **Role** — what were you personally responsible for?
3. **Options** — which alternatives existed, and what constraint decided?
4. **Build** — what did the end-to-end system do?
5. **Evidence** — what changed, how was it measured, and what remained weak?

> We needed to reduce [problem] for [users/business]. I owned [scope and
> decisions]. We considered [alternatives] and selected [approach] because
> [constraint]. The system [one-sentence data/model path]. In [evaluation], it
> changed [metric] from [baseline] to [result], with [cost, latency, or caveat].

Keep the opening high level. Give the interviewer a map and let the questions choose where to descend.

---

## 6. The five-level depth ladder

| Level | Expected depth | Example |
|---|---|---|
| 0 — Summary | Problem, role, approach, result | “Give me the overview.” |
| 1 — System | Components, flow, interfaces, constraints | “Draw the architecture.” |
| 2 — Decision | Alternatives, evidence, trade-offs | “Why this model?” |
| 3 — Mechanism | Objective, equations, algorithm, implementation | “How exactly was the loss computed?” |
| 4 — Boundary | Failure, counterfactual, scale, uncertainty | “What breaks under shift or at 10×?” |

A weak answer repeats Level 0 with more words. A strong answer changes abstraction as the interviewer descends.

For each major noun in your resume bullet—“ranking,” “fine-tuned,” “RAG,” “agent,” “multimodal,” “real time,” “personalized,” “scaled”—write one question at Levels 2, 3, and 4.

---

## 7. Core project question bank

### Problem, ownership, and baseline

1. What user or business decision did the model improve?
2. Why ML? What deterministic baseline did you try?
3. What was the cost of false positives versus false negatives?
4. Which requirement was ambiguous, and how did you resolve it?
5. What did you deliberately exclude from v1?
6. Which decisions and implementation were yours?

### Data and labels

7. Where did the data come from, and what was one training example?
8. How were labels produced, and what label error did you expect?
9. Why was the split faithful to production?
10. How did you prevent temporal, entity, target, or feature leakage?
11. Which cases or populations were underrepresented?
12. How did training and serving distributions differ?
13. What would you collect more of instead of scaling all data uniformly?

### Objective and modeling

14. Write the learning objective or scoring function.
15. How did it align—or fail to align—with the product goal?
16. What were the simple and production baselines?
17. Which alternatives lost, and what evidence decided?
18. Which inductive bias or architectural choice mattered most?
19. What regularization, constraints, or hyperparameter search did you use?
20. Which ablation changed your understanding?
21. What changes with one tenth of the data or compute?

### Training and implementation

22. Walk through one example from raw data to parameter update.
23. What were the important feature or tensor shapes?
24. What optimizer, schedule, batch size, and precision did you use?
25. What limited training: compute, memory, communication, data, or stability?
26. How did you reproduce runs and track data/model lineage?
27. Which training bug was hardest to diagnose?
28. What would you observe if labels, sampling, or gradients were wrong?

### Evaluation and experimentation

29. Which offline metric was primary, and why?
30. What did the aggregate metric hide? Which slices mattered?
31. How did you choose thresholds and calibrate uncertainty?
32. How did you estimate variance or significance?
33. What was the human-evaluation protocol, if any?
34. Why should offline improvement transfer online?
35. What were the experiment unit, sample, duration, and guardrails?
36. Did an offline gain ever fail online? Why?
37. Which error category received the most work?

### Production and operations

38. Separate precomputation, online serving, and feedback paths.
39. What were latency, throughput, memory, and cost budgets?
40. What happened when a feature, dependency, model, or tool failed?
41. How did you version, release, and roll back?
42. How did you monitor quality without immediate ground truth?
43. How did you detect drift and silent regressions?
44. Which incident changed the design?
45. What breaks first at 10× traffic or context/data volume?
46. How did privacy, fairness, abuse, or safety alter the design?

### Retrospective

47. Where did you disagree with the team?
48. What is the weakest part of the project?
49. What would you do differently with today's models and infrastructure?
50. What reusable system, dataset, evaluation, or practice remained?
51. Which claim on your resume is most likely to be misunderstood?

---

## 8. Specialized probe tracks

Use only the tracks that match your resume.

### Classical ML, ranking, and recommendation

- Label delay, censoring, leakage, negative sampling, and imbalance
- Pointwise, pairwise, and listwise objectives
- Calibration, thresholds, ranking metrics, and business constraints
- Candidate generation, ranking, reranking, and diversity
- Position bias, feedback loops, exploration, and offline/online mismatch

### LLM training and post-training

- Data mixture, deduplication, contamination, tokenization, and packing
- Pretraining, SFT, preference optimization, and RL trade-offs
- Full fine-tuning, LoRA, QLoRA, adapters, and forgetting
- Reward quality, reward hacking, and evaluation contamination
- Batching, quantization, KV cache, latency, memory, and unit cost

### RAG and search

- Ingestion, chunking, metadata, freshness, permissions, and access control
- Sparse, dense, hybrid retrieval, negative mining, and reranking
- Recall@k, MRR, nDCG, and retrieval/generation evaluation separation
- Context construction, citation integrity, abstention, and hallucination
- RAG versus long context, fine-tuning, or deterministic tools

### Agents and tool-using systems

- Why an agent instead of a fixed workflow
- Tool schemas, selection, validation, and permissions
- Context, state, durable memory, knowledge, and provenance
- Retries, idempotency, checkpoints, cancellation, and escalation
- Prompt injection, least privilege, approval gates, and irreversible actions
- Task, step, trajectory, recovery, cost, latency, and safety evaluation

### Multimodal, vision, and diffusion

- Encoders, fusion, cross-attention, alignment, and contrastive objectives
- Annotation quality, grounding, hard negatives, and modality imbalance
- Resolution, frame sampling, temporal alignment, and augmentation
- Perception versus reasoning failures and modality-reliance tests
- Diffusion objective, noise schedule, conditioning, guidance, and sampling cost

---

## 9. When you reach your boundary

Do not bluff. Use this sequence:

1. **State the boundary:** “I did not own that component, so I do not want to imply implementation details I cannot verify.”
2. **Share what you know:** explain the interface and observed behavior.
3. **Declare assumptions:** “Assuming the sampler was approximately uniform…”
4. **Reason from first principles:** explain the competing effects.
5. **Propose verification:** name the log, experiment, ablation, metric, or code path you would inspect.

Useful language:

- “I do not remember the exact value; the relevant order of magnitude was…”
- “That decision was owned by another engineer. My interface with it was…”
- “I have not tested that. My hypothesis is X because Y; I would verify it with Z.”

An honest, structured boundary is stronger than confident fabrication.

---

## 10. Common failure modes

- A polished overview collapses under the second “why?”
- The story starts with the stack instead of the problem.
- “We” obscures personal contribution.
- Tools are named without understanding the relevant mechanism.
- Improvement is quoted without baseline, sample, or measurement method.
- One aggregate metric replaces slices and error analysis.
- Offline quality is treated as proof of business impact.
- No concrete production failure or monitoring story exists.
- Data lineage, labels, and leakage controls are vague.
- Every decision appears obvious and every outcome successful.
- Confidential or forgotten details are guessed.
- The opening consumes ten minutes before probing can begin.

---

## 11. Practice formats

### 20-minute depth drill

1. Give a 90-second PROBE overview.
2. Let the partner select one consequential claim.
3. Descend through Levels 1–4 using “why,” “how exactly,” “what evidence,” and “what breaks.”
4. Stop when the answer becomes vague.
5. Identify the missing artifact: equation, number, diagram, experiment, or ownership fact.
6. Re-answer the weak segment in two minutes.

### 50-minute mock

- 5 minutes: selection and overview
- 10 minutes: problem, data, and baseline
- 15 minutes: objective, model, training, and alternatives
- 10 minutes: evaluation, debugging, and experiments
- 7 minutes: production, scale, failure, and safety
- 3 minutes: retrospective and boundary handling

The partner should not distribute questions evenly. Follow the most important or suspicious claim until genuine depth becomes visible.

### Whiteboard replay

Without slides, draw the system and data flow, one training example, the objective, evaluation gates, the production feedback loop, and the component most likely to fail.

---

## 12. Seven-day preparation plan

| Day | Focus | Proof of readiness |
|---|---|---|
| 1 | Select primary and backup projects | Selection scores and exact resume bullets |
| 2 | Reconstruct data and architecture | Draw system and one example without notes |
| 3 | Recover model and training mechanics | Explain objective and one update/inference path |
| 4 | Recover evaluation and experiments | Baselines, metrics, slices, ablations, online evidence |
| 5 | Prepare production and failures | Budgets, monitoring, fallback, incident, 10× behavior |
| 6 | Run a 50-minute no-hint mock | Score every dimension and locate first depth collapse |
| 7 | Repair and replay | Re-answer weak branches and give the overview cold |

For one-day preparation, prioritize: PROBE overview, architecture, labels, objective, three decisions, evaluation evidence, one failure, production numbers, ownership boundaries, and the unknown-handling sequence.

---

## 13. Self-scorecard

| Dimension | 1 — Below bar | 2 — Partial | 3 — Strong | 4 — Exceptional |
|---|---|---|---|---|
| Framing | Cannot explain why it mattered | Problem clear, weak constraints | Quantified problem and baseline | Reframed problem and set non-goals |
| Ownership | Contribution vague | Component ownership only | Decisions and implementation precise | Created cross-team leverage |
| Data/model | Cannot defend labels or approach | Knows design, weak mechanics | Objective, alternatives, implementation | First-principles counterfactual reasoning |
| Evaluation | Metric recitation | Offline evidence with gaps | Baselines, slices, ablations, online evidence | Evaluation changed direction and became reusable |
| Production | No budgets or failure | Partial awareness | Scale, cost, latency, monitoring, recovery | Explicit quality/reliability/safety decisions |
| Communication | Bluffs or rambles | Eventually reaches point | Concise and honest at each level | Makes hard trade-offs unusually clear |

Target at least 3 in every dimension. A high average does not compensate for an ownership, evaluation, or honesty score of 1.

---

## 14. Final checklist

- [ ] I can give 30-second, 2-minute, and 10-minute versions.
- [ ] I can draw the system, data path, evaluation gates, and feedback loop.
- [ ] I know baseline, result, scale, latency, cost, and timeline.
- [ ] I can explain the central objective, algorithm, or decision rule.
- [ ] I have three trade-offs and the evidence behind them.
- [ ] I have a technical failure with a real diagnostic path.
- [ ] I can explain offline/online mismatch and important slices.
- [ ] I can separate my contribution from the team's.
- [ ] I know what breaks under shift, dependency failure, and 10× scale.
- [ ] I know which details are confidential and how to discuss them safely.
- [ ] I can handle an unknown without bluffing.
- [ ] My backup project is ready.

The goal is not to memorize every answer. Recover the evidence and mechanics of your own work so thoroughly that you can reason when the interview leaves your rehearsed path.
