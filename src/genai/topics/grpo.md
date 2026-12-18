# GRPO and RL with Verifiable Rewards

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> GRPO is a PPO variant that replaces the value model with a baseline computed from a group of sampled answers to the same prompt; interviewers ask about it because it powers reasoning models such as DeepSeek-R1 and is the default algorithm for RL with verifiable rewards.

## What it is

For math, code, and other checkable tasks, you do not need a learned reward model. A program can verify the answer, run unit tests, or check the format. This setup is called RL with verifiable rewards (RLVR).

Group Relative Policy Optimization (GRPO), introduced in DeepSeekMath, makes RLVR cheap. For each prompt it samples $G$ completions, scores them, and uses each completion's reward relative to its group as the advantage. No critic is trained, which saves a full model's worth of memory and removes a source of instability.

## The algorithm

1. For each prompt $q$, sample $G$ completions $o_1, \dots, o_G$ from the old policy (typically $G$ between 8 and 64).
2. Score each with a verifier to get rewards $r_1, \dots, r_G$ (for example 1 if correct, 0 otherwise, plus a format reward).
3. Compute the group-relative advantage and broadcast it to every token of that completion:

$$
\hat{A}_{i} = \frac{r_i - \mathrm{mean}(r_1, \dots, r_G)}{\mathrm{std}(r_1, \dots, r_G) + \varepsilon}
$$

4. Optimize a PPO-style clipped objective with token ratio $\rho_{i,t} = \pi_\theta(o_{i,t} \mid q, o_{i,<t}) / \pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})$:

$$
\mathcal{J}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G} \frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \left(\min\left(\rho_{i,t}\hat{A}_{i},\; \mathrm{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_{i}\right) - \beta\, \mathbb{D}_{\text{KL}}^{(i,t)}\right)\right]
$$

5. The KL term is added to the loss rather than to the reward, using the low-variance estimator with $u = \pi_{\text{ref}}/\pi_\theta$ per token: $\mathbb{D}_{\text{KL}} = u - \log u - 1$, which is always non-negative.

Shapes: rewards are `(B, G)`, advantages are `(B, G)` broadcast to `(B*G, T)`, and log-probs and masks are `(B*G, T)`.

**DeepSeek-R1 context.** R1-Zero applied GRPO with rule-based accuracy and format rewards directly to a base model, and long chain-of-thought and self-verification emerged. R1 added a small cold-start SFT stage for readability, then reasoning RL, rejection-sampled SFT, and a final RL stage. Smaller "R1-Distill" models were trained by SFT on R1's reasoning traces.

## What you should be able to write

- Group-normalized advantages from a `(B, G)` reward tensor (AIC-GEN-010 in the [question bank](../../MLC/ai-coding.md); answer: [grpo_advantages.py](../../MLC/problems/genai/grpo_advantages.py)).
- The full GRPO loss with clipping, the k3 KL estimator, and masked token aggregation.
- A simple verifier reward: parse the final boxed answer, compare to ground truth, and add a format bonus.
- An explanation of why a group where every reward is equal contributes zero gradient.

## Key trade-offs and focus points

- **No value model.** This saves memory and removes critic training, but it needs many samples per prompt, so rollout compute grows with $G$.
- **Length bias.** The $1/|o_i|$ normalization makes long wrong answers less penalized per token, which inflates response length. Dividing by the group std also up-weights prompts that are too easy or too hard. **Dr. GRPO** removes both normalizations.
- **DAPO** adds decoupled clipping with a higher upper bound ("clip-higher") to prevent entropy collapse, dynamic sampling that drops all-correct and all-wrong groups, token-level loss aggregation, and overlong-response penalties. It also drops the KL term.
- **KL term.** Many recent RLVR recipes set $\beta = 0$ or very small, because drifting from the reference is the goal. Keeping a KL term stabilizes training on noisier rewards.
- **Prompt difficulty.** Prompts with pass rates near 0 or 1 give no signal. Filter or curriculum-schedule prompts toward medium difficulty.
- **Reward hacking still happens.** Examples include tests that can be bypassed, answer formats that fool the parser, or hedged multiple answers. Harden the verifier.
- **Train and inference mismatch.** Rollouts from vLLM or SGLang produce slightly different log-probs than the trainer. Importance-sampling corrections or recomputing log-probs are common fixes.
- **Variants.** GSPO uses a sequence-level ratio for stability, especially with MoE models.

## Questions to ask the interviewer

- Is the task verifiable? If not, do we have a reward model or LLM judge, and how robust is it?
- What is the starting checkpoint: a base model or an SFT model with reasoning traces?
- What is the rollout budget (prompts per step, $G$, maximum generation length)?
- Do we care about response length or inference cost in the final model?
- Which inference engine generates rollouts, and how are weights synced to it?

## Common interview questions

- How does GRPO replace the value function, and what does it cost?
- Write the advantage computation. What happens when all $G$ rewards are equal?
- Why can GRPO increase response length, and how does Dr. GRPO fix it?
- Why is the KL term in the loss instead of the reward? Why use the $u - \log u - 1$ estimator?
- What is RLVR, and why does it work well for math and code but not for open-ended chat?
- Compare GRPO with PPO and DPO in memory, sample cost, and data requirements.
- What did DeepSeek-R1-Zero show, and why did R1 still add SFT stages?

## Further reading

- [DeepSeekMath (introduces GRPO)](https://arxiv.org/abs/2402.03300)
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948)
- [Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO)](https://arxiv.org/abs/2503.20783) and [DAPO](https://arxiv.org/abs/2503.14476)
- Practice: [TorchLeet GRPO](https://github.com/Exorust/TorchLeet/tree/main/v3/alignment-training/grpo)
