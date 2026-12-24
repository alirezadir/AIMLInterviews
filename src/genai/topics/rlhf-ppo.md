# RLHF with Reward Models and PPO

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> RLHF trains a reward model on human preference pairs and then optimizes the LLM against it with PPO under a KL leash to a reference model; interviewers ask about it because it is the canonical alignment pipeline and the baseline every newer method is compared to.

## What it is

Humans find it easier to compare two answers than to write a perfect one. RLHF turns those comparisons into a learned reward model, then uses reinforcement learning to make the policy produce answers the reward model scores highly.

The classic pipeline has three stages: SFT, reward modeling, and RL with PPO. A KL penalty keeps the policy close to the SFT model. Without it, the policy quickly finds outputs that fool the reward model (reward hacking).

## The algorithm

**1. Reward model (Bradley-Terry).** Put a scalar head on an SFT model. For prompt $x$, chosen $y_w$, and rejected $y_l$:

$$
\mathcal{L}_{\text{RM}} = -\log \sigma\left(r_\phi(x, y_w) - r_\phi(x, y_l)\right)
$$

The reward is read from the hidden state of the final token.

**2. RL objective.** Maximize reward while staying close to the reference policy $\pi_{\text{ref}}$ (the frozen SFT model):

$$
\max_{\pi_\theta} \; \mathbb{E}_{x, y \sim \pi_\theta}\left[r_\phi(x, y)\right] - \beta\, \mathrm{KL}\left(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\right)
$$

In practice the KL is applied per token as a reward: $r_t = -\beta\left(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\text{ref}}(a_t \mid s_t)\right)$, and the reward-model score is added at the last token.

**3. Advantages with GAE.** A value head $V_\psi$ estimates expected return per token. With $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$:

$$
\hat{A}_t = \sum_{l \ge 0} (\gamma \lambda)^l \, \delta_{t+l}
$$

For LLMs, $\gamma = 1$ is common and $\lambda$ is around 0.95.

**4. PPO clipped surrogate.** With ratio $\rho_t = \pi_\theta(a_t \mid s_t) / \pi_{\theta_{\text{old}}}(a_t \mid s_t)$:

$$
\mathcal{L}_{\text{clip}} = -\mathbb{E}_t\left[\min\left(\rho_t \hat{A}_t,\; \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\, \hat{A}_t\right)\right]
$$

The total loss adds a value loss $c_v (V_\psi(s_t) - \hat{R}_t)^2$ (often also clipped) and sometimes an entropy bonus.

**Loop:** sample responses from the policy, score them with the reward model, compute per-token log-probs under policy, old policy, and reference, compute GAE, then run a few PPO epochs over minibatches of this rollout. Shapes: log-probs, values, and advantages are all `(B, T_response)`, masked to response tokens.

## What you should be able to write

- The Bradley-Terry reward-model loss from paired scores.
- The PPO clipped loss from `logp_new`, `logp_old`, `advantages`, and a mask (AIC-GEN-009 in the [question bank](../../MLC/ml-coding.md); answer: [ppo_clip_loss.py](../../MLC/problems/genai/ppo_clip_loss.py)).
- GAE as a reverse loop over time steps.
- The per-token KL-shaped reward and where the reward-model score is placed.

## Key trade-offs and focus points

- **Four models in memory.** Policy, reference, reward model, and value model. This is the main reason teams moved to DPO (no RL) or GRPO (no value model).
- **Rollout cost.** Generation dominates wall-clock time. Production systems use a fast inference engine (for example vLLM) for rollouts and sync weights to the trainer.
- **Reward hacking.** The policy exploits reward-model blind spots: length, sycophancy, confident tone, or formatting. Mitigate with the KL penalty, reward-model ensembles, length penalties, periodic reward-model retraining on fresh policy samples, and human spot checks.
- **$\beta$ tuning.** Too low and the policy drifts and hacks. Too high and it barely moves. Adaptive KL controllers target a fixed KL value.
- **Stability details.** Advantage whitening, value-head warm-up, reward normalization, gradient clipping, and small clip $\epsilon$ (about 0.2) all matter.
- **When to choose it.** PPO with a reward model handles non-verifiable goals like helpfulness and is fully on-policy. For verifiable tasks (math, code), GRPO-style RLVR is simpler. For offline preference data, DPO is cheaper.

## Questions to ask the interviewer

- Do we have preference data already, or must we collect it? What is the labeling budget?
- Is the target behavior verifiable (tests, exact answers) or subjective?
- How many GPUs do we have, and can we afford a separate value model and reward model?
- How will we detect reward hacking: human evals, held-out reward models, or rule-based checks?

## Common interview questions

- Derive the Bradley-Terry reward-model loss. Why does only the reward difference matter?
- Why does PPO clip the ratio, and what happens with no clipping?
- What is the role of the value function, and why is GAE used?
- Where does the KL penalty enter, and what happens if $\beta = 0$?
- Give three examples of reward hacking and how you would catch them.
- Why is the reward assigned only at the last token, and how is credit spread to earlier tokens?
- Compare PPO, DPO, and GRPO in memory, data needs, and stability.

## Further reading

- [Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/abs/2203.02155)
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)
- Practice: [TorchLeet PPO-RLHF](https://github.com/Exorust/TorchLeet/tree/main/v3/alignment-training/ppo-rlhf)
