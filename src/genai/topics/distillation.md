# Knowledge Distillation

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> Distillation trains a small student model to imitate a larger teacher's output distribution; interviewers ask about it because it is how most small production LLMs and reasoning models are made, and the loss has several easy-to-miss details.

## What it is

A teacher's full probability distribution carries more information than a one-hot label. If the teacher gives "cat" 0.7 and "dog" 0.2, the student learns that those classes are similar. Hinton called this "dark knowledge." Matching these soft targets usually gives a better student than training on hard labels alone.

For LLMs, distillation takes three forms. Logit distillation matches per-token distributions. Sequence-level distillation fine-tunes on teacher-generated text. On-policy distillation lets the student generate and has the teacher grade each token.

## The algorithm

**Classic soft-target loss.** With teacher logits $z^T$, student logits $z^S$, temperature $\tau$, and $p^{(\tau)} = \mathrm{softmax}(z / \tau)$:

$$
\mathcal{L} = \alpha\, \tau^2\, \mathrm{KL}\left(p_T^{(\tau)} \,\|\, p_S^{(\tau)}\right) + (1 - \alpha)\, \mathrm{CE}\left(y,\, \mathrm{softmax}(z^S)\right)
$$

1. Run the teacher in `eval()` mode under `no_grad` to get logits of shape `(B, V)`, or `(B, T, V)` for LMs.
2. Soften both sets of logits with the same $\tau$ (often 2 to 5).
3. Compute KL(teacher ‖ student). In PyTorch: `F.kl_div(F.log_softmax(zS / tau, -1), F.softmax(zT / tau, -1), reduction="batchmean")`. The first argument is the student's log-probs.
4. Multiply by $\tau^2$. The soft-target gradients scale as $1/\tau^2$, so this keeps their magnitude comparable to the hard-label term when you change $\tau$.
5. Add the hard-label cross-entropy at $\tau = 1$, weighted by $1 - \alpha$.

**LLM variants.**
- **Token-level logit distillation:** apply the KL at every response position over the vocabulary. Teacher and student must share a tokenizer. Storing full logits is expensive (vocabularies are 128K to 256K), so teams store top-k logits.
- **Sequence-level distillation:** sample outputs from the teacher and run plain SFT on them. It needs only text, so it works with API-only teachers. DeepSeek-R1-Distill models were trained this way on reasoning traces.
- **On-policy distillation:** the student samples, and the teacher provides per-token log-probs on the student's own outputs. The loss is usually reverse KL, $\mathrm{KL}(p_S \,\|\, p_T)$. This fixes the train and test mismatch (exposure bias) of off-policy methods. GKD and MiniLLM are examples.

## What you should be able to write

- The temperature-scaled distillation loss with the $\tau^2$ factor and correct `F.kl_div` argument order (AIC-GEN-008 in the [question bank](../../MLC/ml-coding.md)).
- A per-token LM distillation loss with masking over response tokens.
- An on-policy distillation step: student generates, teacher scores, compute reverse KL per token.
- An explanation of why forward KL is mode-covering and reverse KL is mode-seeking.

## Key trade-offs and focus points

- **Temperature.** Higher $\tau$ exposes more of the teacher's relative preferences among wrong answers. Too high and the signal becomes uniform noise.
- **Forward versus reverse KL.** Forward KL makes the student spread mass over everything the teacher might say, which can produce bland or hallucinated mixtures in a small model. Reverse KL makes it commit to the teacher's main modes.
- **Capacity gap.** A very large teacher can be a worse teacher for a tiny student than a medium-sized one. Intermediate "teacher assistant" models can help.
- **Cost.** Logit distillation needs teacher forward passes or stored logits. Sequence-level needs only generation. On-policy needs online teacher inference during training, but is often far more sample-efficient than RL.
- **Reasoning distillation.** SFT on long chain-of-thought traces transfers reasoning surprisingly well to small models. Filter traces for correctness (rejection sampling) and watch for length blow-up.
- **Licensing and terms of use.** Many API providers forbid using outputs to train competing models. Ask about this.

## Questions to ask the interviewer

- Do we have white-box access to teacher logits, or only generated text?
- Do teacher and student share a tokenizer?
- What is the latency or memory budget that defines the student size?
- Is the target a narrow task or general capability?
- Can we afford teacher inference online during training?

## Common interview questions

- Why do soft targets help more than hard labels?
- Where does the $\tau^2$ factor come from?
- Forward KL versus reverse KL for distillation: which would you use and why?
- How would you distill a 70B chat model into a 7B model with only API access to the teacher?
- What is on-policy distillation, and how does it relate to RL?
- How was DeepSeek-R1 distilled into small models, and why did that beat running RL on them directly?

## Further reading

- [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
- [Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947)
- [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes (GKD)](https://arxiv.org/abs/2306.13649)
- Practice: [TorchLeet knowledge distillation](https://github.com/Exorust/TorchLeet/tree/main/v3/modern-architectures/knowledge-distillation)
