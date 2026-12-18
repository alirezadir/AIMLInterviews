# LoRA and QLoRA

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> LoRA freezes the pretrained weights and trains a small low-rank update instead, and QLoRA does the same on top of a 4-bit base model; interviewers ask about them because they are the default way to fine-tune LLMs on limited hardware.

## What it is

Fine-tuning changes the weights by some $\Delta W$. LoRA (Low-Rank Adaptation) assumes this change has low intrinsic rank, so it writes $\Delta W = BA$ with a small rank $r$. Only $A$ and $B$ are trained. The base weights stay frozen, so gradients and optimizer states exist only for a tiny fraction of the parameters.

QLoRA goes further. It stores the frozen base in 4-bit NormalFloat (NF4) and back-propagates through it into BF16 LoRA adapters. This made fine-tuning a 65B model possible on a single 48 GB GPU.

## The algorithm

For a linear layer with frozen $W_0 \in \mathbb{R}^{d_{out} \times d_{in}}$:

$$
h = W_0 x + \frac{\alpha}{r} B A x, \qquad A \in \mathbb{R}^{r \times d_{in}},\; B \in \mathbb{R}^{d_{out} \times r},\; r \ll \min(d_{in}, d_{out})
$$

1. Initialize $A$ randomly (Kaiming uniform or Gaussian) and $B = 0$. The update starts at exactly zero, so the model begins identical to the base.
2. Freeze $W_0$ (`requires_grad=False`). Train only $A$ and $B$.
3. Scale the update by $\alpha / r$. This keeps the effective learning rate roughly stable when you change $r$. rsLoRA uses $\alpha / \sqrt{r}$, which behaves better at high rank.
4. With batch-major input `x` of shape `(N, d_in)`: `y = x @ W0.T + (alpha / r) * (x @ A.T) @ B.T`. Compute `x @ A.T` first so the intermediate is only `(N, r)`.
5. For deployment, merge: $W = W_0 + \frac{\alpha}{r} BA$. Merged inference has zero extra latency.

Trainable parameters per layer: $r(d_{in} + d_{out})$ instead of $d_{in} d_{out}$. For $d = 4096$ and $r = 16$ that is about 131K versus 16.8M, roughly 0.8%.

**QLoRA additions:**
- **NF4 storage.** Quantile-based 4-bit levels suited to normally distributed weights, with block-wise scales (block size 64).
- **Double quantization.** The per-block scales are themselves quantized to 8-bit, saving about 0.37 bits per parameter.
- **Paged optimizers.** Optimizer states use unified memory so they can page to CPU during memory spikes instead of crashing.
- Compute happens in BF16: each 4-bit block is dequantized on the fly in the forward and backward passes.

## What you should be able to write

- A `LoRALinear` module that wraps `nn.Linear`, freezes it, and adds $A$, $B$, and scaling in about 10 lines (AIC-GEN-001 in the [question bank](../../MLC/ai-coding.md); answer: [lora_linear.py](../../MLC/problems/genai/lora_linear.py)).
- `apply_lora(model, target_modules)` that swaps matching linear layers, and `merge_lora` that folds the update back into $W_0$.
- A proof that merged and unmerged outputs match, and a count of trainable versus total parameters.
- A memory estimate for full fine-tuning versus LoRA versus QLoRA on a 7B or 70B model.

## Key trade-offs and focus points

- **Rank and alpha.** $r$ between 8 and 64 is typical. A common heuristic is $\alpha = r$ or $\alpha = 2r$. Higher rank helps on tasks that are far from pretraining, such as new domains, code, or math.
- **Target modules.** Applying LoRA to all linear layers (q, k, v, o and the MLP gate, up, and down projections) usually beats attention-only, at the same parameter budget.
- **Learning rate.** LoRA needs a higher learning rate than full fine-tuning, often around 1e-4 to 2e-4.
- **Quality.** LoRA matches full fine-tuning on many instruction tasks but can lag on large-scale continued pretraining. It also tends to forget less of the base model's abilities.
- **Merging with QLoRA.** Merging into a 4-bit base requires dequantizing, merging, and re-quantizing, which adds error. Usually you merge into a BF16 copy of the base.
- **Serving.** Unmerged adapters let one base model serve many tenants with hot-swappable adapters (multi-LoRA serving in vLLM, S-LoRA), at a small latency cost.
- **Variants.** DoRA splits each weight into a magnitude vector and a direction, applies LoRA to the direction, and often closes part of the gap to full fine-tuning.

## Questions to ask the interviewer

- What model size and GPU memory do we have? Is 4-bit loading acceptable for quality?
- How far is the target task from the pretraining distribution?
- Will we serve one fine-tuned model or many adapters per customer?
- Do we need to merge for latency, or keep adapters separate?

## Common interview questions

- Why is $B$ initialized to zero and not $A$? (Hint: if both were zero, neither would receive gradient.)
- What does $\alpha / r$ do, and what happens when you double $r$ without changing $\alpha$?
- Where do the memory savings come from: weights, gradients, optimizer states, or activations?
- Which modules would you target, and why?
- Explain NF4, double quantization, and paged optimizers.
- How do you merge a LoRA adapter, and when can you not merge cleanly?
- LoRA versus full fine-tuning: when would you pick each?

## Further reading

- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353)
- Practice: [TorchLeet LoRA](https://github.com/Exorust/TorchLeet/tree/main/v3/alignment-training/lora)
