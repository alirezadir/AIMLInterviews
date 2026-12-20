# LLM Evaluation

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> Open-ended outputs have no single right answer, so accuracy alone does not work. Interviewers use evaluation to separate people who have shipped LLM features from people who have only prototyped them.

## What it is
LLM evaluation answers three questions: is this version good enough to ship, is it better than the last one, and is it still working in production. It combines **offline** evaluation on fixed datasets, **online** evaluation with real users, and **monitoring** of live traffic.

There are four families of scoring:
1. **Reference-based checks:** exact match, F1, BLEU or ROUGE against a gold answer. Cheap, but they punish valid paraphrases.
2. **Programmatic checks:** unit tests for code, schema validity for JSON, a calculator for math, regexes for forbidden content. Reliable whenever correctness can be verified.
3. **Model-based judges (LLM-as-judge):** a strong model scores outputs against a rubric, or picks the better of two outputs.
4. **Human evaluation:** expert raters or user feedback. The ground truth everything else is calibrated against, but slow and expensive.

## The algorithm
**Building an evaluation set:**
1. Write down what "good" means for the product: task success, faithfulness, tone, safety, format.
2. Collect 100 to 500 realistic inputs from logs or domain experts, covering common cases, hard cases, and known past failures. Keep a held-out slice no one tunes against.
3. For each input, store a reference answer or a rubric, plus tags (topic, difficulty, language) for slicing.
4. Add every production failure you fix as a regression case.

**Setting up an LLM judge:**
1. Give the judge a specific rubric with a small scale (pass/fail or 1 to 5) and ask for a short justification before the score.
2. Label 100 to 200 examples by hand and measure judge–human agreement (accuracy or Cohen's kappa). Iterate on the rubric until agreement is close to human–human agreement.
3. For pairwise comparisons, run both orders and count a win only if it holds in both, to cancel position bias.
4. Re-check agreement whenever the judge model or rubric changes.

**Comparing versions:** report the metric with a confidence interval (bootstrap over examples), break results down by slice, and treat small differences on a few hundred examples as noise.

## What you should be able to write
- A harness that runs a model over a dataset, applies programmatic checks, and reports pass rate by tag.
- A pairwise judge wrapper that randomizes order and aggregates win rate with ties.
- A bootstrap confidence interval for a pass rate or win rate.
- Cohen's kappa between judge and human labels.
- Retrieval metrics (recall@k, MRR, nDCG) for the RAG case; see [metrics for AI system design](../../MLSD/mlsd-metrics.md).

## Key trade-offs and focus points
- **Judge biases.** Position bias, length bias (longer answers score higher), self-preference (a model favors its own outputs), and leniency. Mitigate with order swapping, length-controlled rubrics, a different model family as judge, and human spot checks.
- **Public benchmarks versus your own.** Public benchmarks (MMLU, GPQA, SWE-bench, and others) are useful for picking a base model but saturate quickly and may be contaminated by training data. Product decisions need a private set built from your own traffic.
- **Pointwise versus pairwise.** Pairwise comparisons are more sensitive and more consistent for judges. Pointwise scores are easier to track over time.
- **Component versus end-to-end.** Evaluate retrieval, tool selection, and generation separately to localize failures, and the whole system end to end to decide on a launch.
- **Agents.** Score trajectories, not just final answers: success rate, steps and cost per success, invalid tool calls, and safety violations. Check final state (files, database rows) rather than the transcript when you can.
- **Online.** A/B test on task success and user signals (thumbs, edits, retries, escalations) with guardrail metrics for latency, cost, and safety. Arena-style pairwise human voting with Elo or Bradley–Terry ratings ranks general chat models.
- **Non-determinism.** Fix temperature and seeds where possible, sample several times for high-variance tasks, and report variance.

## Questions to ask the interviewer
- What does a bad output cost: an annoyed user, a wrong decision, a legal or safety incident?
- Is there labeled data or expert time for labeling? How fast must evaluation run (every commit, every release)?
- Which failures have users already reported?
- Is the comparison against a previous version, a competitor, or a fixed bar?

## Common interview questions
- How would you evaluate a customer-support chatbot before launch, and after?
- How do you know your LLM judge is trustworthy?
- Your new prompt wins on the offline set but loses the A/B test. What could explain it?
- How do you evaluate a RAG system end to end?
- How do you detect benchmark contamination?
- How do you evaluate an agent that takes 30 steps?

## Further reading
- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena (Zheng et al., 2023)](https://arxiv.org/abs/2306.05685)
- [Chatbot Arena: an open platform for evaluating LLMs by human preference (Chiang et al., 2024)](https://arxiv.org/abs/2403.04132)
- [Holistic Evaluation of Language Models (HELM, Liang et al., 2022)](https://arxiv.org/abs/2211.09110)
- [G-Eval: NLG evaluation using GPT-4 with better human alignment (Liu et al., 2023)](https://arxiv.org/abs/2303.16634)
- [RAGAS (Es et al., 2023)](https://arxiv.org/abs/2309.15217)
