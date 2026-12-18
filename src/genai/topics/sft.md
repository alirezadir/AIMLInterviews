# Supervised Fine-Tuning (SFT)

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> SFT trains a pretrained LLM on (prompt, response) demonstrations with next-token loss on the response only; interviewers ask about it because almost every post-training pipeline starts here, and the small details (masking, templates, packing) cause most real bugs.

## What it is

A base model predicts the next token of web text. SFT, also called instruction tuning, turns it into an assistant by continuing training on curated conversations. The objective is still cross-entropy, but it is applied only to the tokens the assistant should produce, not to the system prompt or the user turn.

SFT teaches format, tone, and task-following behavior. It mostly surfaces abilities the base model already has rather than teaching new knowledge. That is why a few thousand high-quality examples can matter more than millions of noisy ones (the LIMA result).

## The algorithm

1. Render each conversation with the model's **chat template**, for example `<|user|> ... <|assistant|> ... <|end|>`. The template must match the one used at inference.
2. Tokenize into `input_ids` of shape `(B, T)` and build `labels` as a copy.
3. Set `labels = -100` (the ignore index) for every token that is not assistant output: system, user, tool results, and padding. Keep the end-of-turn token in the loss so the model learns to stop.
4. Run the forward pass to get `logits` of shape `(B, T, V)`. Shift by one: predict `labels[:, 1:]` from `logits[:, :-1]`.
5. Compute the masked token-level loss and back-propagate.

With mask $m_t \in \{0, 1\}$ over response tokens:

$$
\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{\sum_{b,t} m_{b,t}} \sum_{b,t} m_{b,t} \log p_\theta\left(y_{b,t} \mid y_{b,<t}\right)
$$

**Packing.** To avoid wasting compute on padding, several short examples are concatenated into one sequence of length $T$. Correct packing resets position ids per example and uses a block-diagonal (varlen) attention mask so examples cannot attend to each other.

## What you should be able to write

- The masked cross-entropy loss with the shift-by-one and `ignore_index=-100` (AIC-GEN-011 in the [question bank](../../MLC/ai-coding.md); answer: [sft_masked_loss.py](../../MLC/problems/genai/sft_masked_loss.py)).
- A function that builds the label mask from a tokenized multi-turn chat, given the assistant-turn spans.
- A packing collator that returns `input_ids`, `position_ids`, and `cu_seqlens` (cumulative sequence lengths) for varlen attention.
- A back-of-envelope memory estimate: full fine-tuning with AdamW in mixed precision needs about 16 bytes per parameter before activations (BF16 weights and grads, FP32 master weights, two FP32 Adam moments).

## Key trade-offs and focus points

- **Loss normalization.** Averaging per sequence weights short answers more than averaging per token. With gradient accumulation, divide by the total number of response tokens across all micro-batches, not by each micro-batch's count.
- **Template mismatch** between training and serving is one of the most common silent regressions. Check special tokens, BOS/EOS, and generation prompts.
- **Data quality beats quantity.** Deduplicate, filter for correctness, balance task mix, and decontaminate against eval sets.
- **Catastrophic forgetting.** Long or narrow SFT erodes general skills. Mitigations include mixing in general instruction or pretraining data, a lower learning rate, fewer epochs, and LoRA (which tends to forget less).
- **Hyperparameters.** Typical full fine-tuning uses a learning rate around 1e-5 to 2e-5 with warmup and cosine decay, and 1 to 3 epochs. More epochs on small data overfits quickly.
- **Limits.** SFT only imitates. It cannot learn from negative examples and is bounded by demonstration quality, which motivates preference tuning (DPO, RLHF) and RL with verifiable rewards.
- **Memory.** Use gradient checkpointing, FSDP or ZeRO sharding, and FlashAttention for long sequences.

## Questions to ask the interviewer

- How large is the base model, and what GPU budget do we have? Is full fine-tuning feasible or should we use LoRA?
- Where do the demonstrations come from (human, synthetic from a stronger model, logs), and how many are there?
- Are the conversations multi-turn or tool-using? Should earlier assistant turns also be trained on?
- Which capabilities must not regress, and which evals measure them?
- Will this model later go through preference tuning or RL?

## Common interview questions

- Why mask the prompt tokens? What happens if you do not? (Hint: the model wastes capacity learning to generate user text.)
- How do you handle packing without cross-contamination between examples?
- Per-token versus per-sequence loss averaging: which bias does each introduce?
- Your SFT model rambles and never stops. What do you check first? (Hint: is EOS in the loss?)
- How would you detect and reduce catastrophic forgetting?
- When is SFT alone enough, and when do you need DPO or RL?
- How do you build an SFT dataset from a stronger teacher model, and what are the risks?

## Further reading

- [Training language models to follow instructions with human feedback (InstructGPT)](https://arxiv.org/abs/2203.02155)
- [Finetuned Language Models Are Zero-Shot Learners (FLAN)](https://arxiv.org/abs/2109.01652)
- [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206)
- Practice (related, memory): [TorchLeet gradient checkpointing](https://github.com/Exorust/TorchLeet/tree/main/v3/alignment-training/gradient-checkpointing)
