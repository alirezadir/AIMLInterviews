# Direct Preference Optimization (DPO)

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> DPO aligns an LLM to preference pairs with a simple classification-style loss, with no reward model and no RL loop; interviewers ask about it because it is the most widely used offline preference method and its derivation tests whether you understand the RLHF objective.

## What it is

RLHF learns a reward model and then runs PPO against it. DPO shows that for the KL-regularized RLHF objective, the optimal policy and the reward are tied by a closed-form expression. You can therefore rewrite the reward-model loss directly in terms of the policy and skip both the reward model and the RL step.

Training needs only a frozen reference model (usually the SFT model) and a dataset of (prompt, chosen, rejected) triples. It is as cheap and stable as supervised training.

## The algorithm

**Derivation intuition.**

1. Start from the RLHF objective: $\max_\pi \mathbb{E}[r(x,y)] - \beta\,\mathrm{KL}(\pi \,\|\, \pi_{\text{ref}})$.
2. Its optimal solution is $\pi^*(y \mid x) = \frac{1}{Z(x)}\, \pi_{\text{ref}}(y \mid x)\, \exp\left(r(x,y)/\beta\right)$.
3. Solve for the reward: $r(x,y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$.
4. Plug this into the Bradley-Terry likelihood $\sigma(r(x,y_w) - r(x,y_l))$. The intractable $\log Z(x)$ cancels because both responses share the prompt.

**Loss.** Define the implicit reward $\hat{r}_\theta(x,y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$. Then:

$$
\mathcal{L}_{\text{DPO}} = -\mathbb{E}_{(x, y_w, y_l)}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]
$$

**Steps.**

1. Run policy and reference on chosen and rejected sequences. Logits are `(B, T, V)`.
2. Gather per-token log-probs of the actual tokens, mask out prompt and padding, and **sum** over the response to get sequence log-probs of shape `(B,)`.
3. Compute the margin and apply `-F.logsigmoid(margin)` for numerical stability. Average over the batch.

The gradient scales each pair by $\sigma(\hat{r}_\theta(x,y_l) - \hat{r}_\theta(x,y_w))$. Pairs the model already ranks correctly get little weight, and mis-ranked pairs get a lot.

## What you should be able to write

- The DPO loss from four log-prob vectors and $\beta$ (AIC-GEN-004 in the [question bank](../../MLC/ml-coding.md); answer: [dpo_loss.py](../../MLC/problems/genai/dpo_loss.py)).
- `get_batch_logps(logits, labels, mask)` with the shift-by-one, `gather`, and masked sum.
- The four-line derivation from the RLHF objective to the DPO loss.
- Logging metrics: implicit reward of chosen and rejected, reward accuracy, and margin.

## Key trade-offs and focus points

- **$\beta$** (typically 0.05 to 0.5) sets the strength of the implicit KL constraint. Small $\beta$ lets the policy drift further from the reference.
- **Reference model.** It must stay frozen. Its log-probs can be precomputed once to save memory.
- **Likelihood displacement.** DPO only controls the gap, so the log-probs of both chosen and rejected often go down. Adding an SFT term on chosen responses (as in RPO) helps.
- **Length exploitation.** Summed log-probs and verbose preferred answers push toward longer outputs. Watch length-controlled win rates.
- **Off-policy data.** Pairs sampled from a different model create a distribution shift. Online or iterative DPO, which re-samples pairs from the current policy and re-labels them with a judge or reward model, usually works better.
- **Overfitting.** With near-deterministic preferences, the loss pushes the margin toward infinity. Use few epochs and early stopping.
- **Versus PPO.** DPO is much cheaper and more stable, but it cannot explore and is limited by the coverage of the preference data.

**Variants (one line each):**
- **IPO:** replaces the log-sigmoid with a squared loss toward a fixed margin to avoid overfitting deterministic preferences.
- **KTO:** learns from unpaired thumbs-up or thumbs-down labels using a prospect-theory value function.
- **SimPO:** reference-free; uses the length-normalized average log-prob as the reward plus a target margin.
- **ORPO:** reference-free; adds an odds-ratio preference penalty to the SFT loss in a single stage.

## Questions to ask the interviewer

- Where do the preference pairs come from: humans, an LLM judge, or rule-based checks? Are they on-policy?
- How many pairs do we have, and how noisy are the labels?
- Is there a length or style bias in the chosen responses?
- Can we afford to keep a reference model in memory, or should we precompute its log-probs?

## Common interview questions

- Derive DPO from the KL-regularized RLHF objective. Why does $Z(x)$ cancel?
- What does $\beta$ control, and how would you tune it?
- Why sum the token log-probs instead of averaging them? What changes if you average?
- Chosen log-probs are decreasing during training. Is that a bug?
- When would you prefer PPO or GRPO over DPO?
- Explain the difference between DPO, IPO, KTO, SimPO, and ORPO in one sentence each.

## Further reading

- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290)
- [A General Theoretical Paradigm to Understand Learning from Human Preferences (IPO)](https://arxiv.org/abs/2310.12036)
- [SimPO: Simple Preference Optimization with a Reference-Free Reward](https://arxiv.org/abs/2405.14734)
- Practice: [TorchLeet DPO](https://github.com/Exorust/TorchLeet/tree/main/v3/alignment-training/dpo)
