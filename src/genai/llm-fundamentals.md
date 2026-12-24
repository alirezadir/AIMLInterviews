# <a name="genai-fundamentals"></a> GenAI, LLM, and Agentic AI Fundamentals (Breadth)

[← Back to all modules](../../README.md#interview-modules)

LLMs and foundation models are now expected breadth knowledge for AI engineering roles, not a specialty. A breadth round usually moves quickly across many topics, so aim to explain each concept in two or three sentences, name the trade-off, and go one level deeper when asked.

This chapter is organized from the model outward:

1. [Transformer and LLM internals](#1-transformer-and-llm-internals)
2. [Training: pretraining to post-training](#2-training-pretraining-to-post-training)
3. [Inference and serving](#3-inference-and-serving)
4. [Prompting, decoding, and adding knowledge](#4-prompting-decoding-and-adding-knowledge)
5. [Agentic AI fundamentals](#5-agentic-ai-fundamentals)
6. [Evaluation](#6-evaluation)
7. [Multimodal and generative media](#7-multimodal-and-generative-media)
8. [Sample questions](#8-sample-questions)

Each **deep-dive** link below opens a short topic page with the algorithm, what you should be able to write, focus points, and questions to ask the interviewer. For implementation practice, use the [ML Coding chapter](../MLC/ml-coding.md). For end-to-end designs, use [AI System Design](../MLSD/ml-system-design.md).

## Deep-dive topic pages

| Area | Topics |
| --- | --- |
| Architecture | [Transformer and attention](./topics/transformer-attention.md) · [Positional encodings and RoPE](./topics/positional-encodings.md) · [MQA, GQA, and MLA](./topics/gqa-mqa.md) · [Mixture of experts](./topics/mixture-of-experts.md) |
| Post-training | [SFT](./topics/sft.md) · [LoRA and QLoRA](./topics/lora.md) · [RLHF with PPO](./topics/rlhf-ppo.md) · [DPO](./topics/dpo.md) · [GRPO and RLVR](./topics/grpo.md) · [Distillation](./topics/distillation.md) |
| Inference | [KV cache and PagedAttention](./topics/kv-cache.md) · [Continuous batching](./topics/continuous-batching.md) · [Speculative decoding](./topics/speculative-decoding.md) · [FlashAttention](./topics/flash-attention.md) · [Quantization](./topics/quantization.md) · [Decoding strategies](./topics/decoding-strategies.md) |
| Applications | [Tokenization and BPE](./topics/tokenization.md) · [RAG](./topics/rag.md) · [Agents and tool use](./topics/agents-tool-use.md) · [LLM evaluation](./topics/llm-evaluation.md) · [Prompt injection and guardrails](./topics/prompt-injection.md) |

## 1. Transformer and LLM internals

- **Self-attention.** Each token builds a query, key, and value. Attention weights are $\mathrm{softmax}(QK^\top/\sqrt{d_k})$. Dividing by $\sqrt{d_k}$ keeps the logits from growing with dimension, which keeps the softmax out of saturation and the gradients stable.
- **Multi-head attention.** Several smaller heads attend in parallel subspaces, then a projection mixes them. Know the shapes: `[B, T, D] → [B, H, T, D/H]`.
- **Attention variants.** MHA → MQA → GQA → MLA trade quality for KV-cache memory. GQA shares each key/value head across a group of query heads and is the default in most open models.
- **Positional information.** Learned and sinusoidal encodings are absolute. RoPE rotates queries and keys so their dot product depends on relative position. ALiBi adds a distance penalty. Long-context extension uses position interpolation, NTK scaling, or YaRN.
- **Block internals.** Modern decoders use pre-norm residual blocks, RMSNorm, and gated MLPs such as SwiGLU.
- **Mixture of experts (MoE).** A router sends each token to the top-k experts, so active parameters are much smaller than total parameters. Load balancing and expert parallelism are the hard parts.
- **Tokenization.** Byte-level BPE and SentencePiece trade vocabulary size against sequence length. Tokenization explains many quirks, such as poor arithmetic and multilingual cost differences. Deep dive: [tokenization and BPE](./topics/tokenization.md).
- **Scaling laws.** Chinchilla-style laws relate loss to parameters and tokens for a fixed compute budget. In practice, models are often trained past compute-optimal to make inference cheaper.

## 2. Training: pretraining to post-training

1. **Pretraining.** Self-supervised next-token prediction on trillions of tokens. Data mixture, deduplication, and quality filtering matter as much as architecture.
2. **Supervised fine-tuning (SFT).** Train on prompt–response demonstrations with loss on response tokens only. SFT teaches format and instruction following.
3. **Preference optimization.** Align outputs with human or AI preferences using RLHF, DPO, or a related method.
4. **Reasoning RL.** Reinforcement learning with verifiable rewards (RLVR), usually with GRPO-style algorithms, trains long chain-of-thought reasoning on math, code, and tool-use tasks.

Modern stacks layer these stages rather than choosing one. A common interview theme is picking the right method for the available data and compute.

| Method | Data required | Extra models | Relative cost | Use when |
| --- | --- | --- | --- | --- |
| **SFT** | Curated prompt → response demonstrations | None | Low | You need format and instruction following. This is almost always the first stage. |
| **RLHF (PPO)** | Human preference labels | Reward model, value model, reference model | High | You need online RL against a learned reward. It is now used mostly where simpler methods fall short. |
| **DPO** | Preference pairs (chosen vs. rejected) | Reference model | Medium | You want offline alignment that trains like SFT, without an RL loop. |
| **SimPO** | Preference pairs | None | Medium-low | You want a DPO-like method without a reference model. |
| **KTO** | Unpaired thumbs-up/down labels | Reference model | Low | You only have binary, noisy feedback. |
| **ORPO** | Preference pairs | None | Low | You want to merge SFT and preference tuning into one stage. |
| **GRPO** | Prompts plus a reward function | Reference model (no value model) | Medium | You want RL without a critic, for example for reasoning. |
| **RLVR** | Tasks with checkable answers (tests, math, valid JSON) | Automated verifier | Medium | Correctness can be verified automatically. |

Key talking points:

- DPO folds the reward model and RL loop into one supervised loss on preference pairs.
- GRPO drops the critic. It normalizes rewards within a group of sampled responses, which saves memory compared with PPO.
- Method rankings depend on scale and data, so treat any single ranking as a hypothesis to test.
- RLAIF replaces human labels with AI feedback. DAPO and Dr. GRPO address stability and length bias in long chain-of-thought RL.

**Parameter-efficient fine-tuning (PEFT).** LoRA trains a low-rank update next to frozen weights. QLoRA does the same on a 4-bit quantized base. PEFT reduces memory and storage and limits forgetting, but full fine-tuning can still win on large domain shifts. Know the main hyperparameters: rank, alpha, target modules, and learning rate.

## 3. Inference and serving

- **Prefill and decode.** Prefill processes the prompt in parallel and is compute-bound. Decode generates one token at a time and is memory-bandwidth-bound.
- **KV cache.** Caching keys and values makes each decode step attend to past tokens without recomputing them. At long context and large batch, the cache can exceed the weights in memory. PagedAttention manages it in fixed-size blocks, and prefix caching reuses shared prompts.
- **Continuous batching.** The scheduler adds and removes requests at every decode step instead of waiting for a whole batch to finish. This raises throughput significantly. Chunked prefill and disaggregated prefill/decode reduce interference between the two phases.
- **Speculative decoding.** A cheap draft proposes several tokens and the target model verifies them in one pass. The acceptance rule keeps the target distribution exact.
- **Quantization.** Post-training quantization (GPTQ, AWQ) and FP8 reduce memory and raise throughput. KV-cache quantization matters at long context.
- **Parallelism.** Tensor, pipeline, sequence, and expert parallelism split models across GPUs. Know which one reduces latency and which one only adds capacity.
- **Metrics.** Time to first token (TTFT), time per output token (TPOT), throughput, and cost per million tokens.

## 4. Prompting, decoding, and adding knowledge

- **Decoding.** Greedy, beam search, temperature, top-k, top-p, and min-p trade diversity against coherence. Structured decoding constrains output to a JSON schema or grammar.
- **In-context learning.** Zero-shot and few-shot prompting, chain-of-thought, and self-consistency. Reasoning models scale test-time compute by thinking longer before answering.
- **Adding knowledge.** RAG grounds answers in fresh or private data and supports citations. Long context is simpler but costs more per request. Fine-tuning changes behavior and style rather than reliably adding facts. Many production systems combine RAG with light fine-tuning. Deep dive: [RAG](./topics/rag.md).
- **Context engineering.** Decide what goes into the context window, in what order, and what gets summarized or dropped. This is often the biggest quality lever in applications.

## 5. Agentic AI fundamentals

An agent is a model running in a loop: it reads state, chooses an action (often a tool call), observes the result, and repeats until it finishes or hits a budget. The model proposes. Deterministic code enforces permissions, budgets, and termination.

- **Tool calling.** The model emits structured arguments that code validates against a schema before execution. The Model Context Protocol (MCP) standardizes how tools and resources are exposed to models.
- **Workflows vs. agents.** Fixed workflows (chains, routing, parallel fan-out) are cheaper and more predictable. Use an open-ended agent only when the steps cannot be known in advance.
- **Planning.** Patterns include ReAct (interleaved reasoning and acting), plan-then-execute, and reflection or self-critique loops.
- **Memory.** Short-term memory is the context window. Long-term memory stores facts or episodes in a retrievable store. Summarization and eviction keep the context within budget.
- **Multi-agent systems.** An orchestrator delegates to specialist subagents with isolated context. This helps with parallel or very broad tasks but adds cost and coordination failures.
- **Reliability and safety.** Use idempotent tools, retries with backoff, human approval for side effects, sandboxing, and defenses against prompt injection from tool outputs. Deep dives: [agents and tool use](./topics/agents-tool-use.md) and [prompt injection and guardrails](./topics/prompt-injection.md).

For agent system design and implementation depth, see the [Agentic AI Systems repo](https://github.com/alirezadir/Agentic-AI-Systems) and the agentic questions in [ML Coding](../MLC/ml-coding.md).

## 6. Evaluation

Evaluation is often the deciding topic in GenAI interviews, because classic accuracy metrics do not capture open-ended quality.

- **Offline evaluation.** Use golden datasets, regression suites, and task-specific checks such as exact match, unit tests, and schema validity.
- **LLM-as-judge.** Score with a rubric or pairwise comparison. Calibrate the judge against human labels and watch for position, length, and self-preference bias.
- **RAG.** Measure retrieval (recall@k, MRR, nDCG) separately from generation (faithfulness, answer relevance, context relevance).
- **Agents.** Measure task success, step efficiency, tool-selection accuracy, cost, and safety violations over full trajectories.
- **Online evaluation.** Use A/B tests, user feedback, and guardrail metrics. Arena-style Elo is useful for comparing general chat quality.
- **Safety.** Red-teaming, jailbreak and prompt-injection robustness, and hallucination and calibration checks.

Deep dive: [LLM evaluation](./topics/llm-evaluation.md).

## 7. Multimodal and generative media

- **Multimodal fusion.** Contrastive dual encoders (CLIP, SigLIP) align image and text embeddings. Adapter models (LLaVA) project vision features into the LLM token space. Native multimodal ("omni") models from the major labs take and produce mixed text, image and audio end to end.
- **Vision-language models (VLMs).** A vision encoder (ViT, SigLIP) feeds a projector and an LLM. Training uses image-text pretraining and visual instruction tuning. Common tasks are VQA, OCR and document understanding, grounding, and UI understanding.
- **Vision-language-action models (VLAs).** These extend VLMs to robot control. Actions are either discrete tokens (RT-2, OpenVLA) or continuous outputs from a diffusion or flow-matching head (π0). Examples: RT-2 (Google DeepMind) builds on PaLI-X and PaLM-E and transfers web knowledge to robot control; OpenVLA is an open 7B model (DINOv2 and SigLIP vision encoders on Llama 2) trained on about 970K real robot demonstrations; π0 pairs a PaliGemma VLM with a flow-matching action expert for high-frequency (about 50 Hz) dexterous control. Training data comes from teleoperated demonstrations and pooled datasets such as Open X-Embodiment.
- **Diffusion vs. autoregressive generation.** Autoregressive models predict the next token and suit discrete, variable-length output. Diffusion models iteratively denoise and suit continuous, high-dimensional output such as images, video, and audio. Diffusion transformers (DiT), latent diffusion, classifier-free guidance, DDIM, and flow matching are the core vocabulary. Few-step distillation and consistency models reduce sampling cost.

## 8. Sample questions

**Architecture**

- Walk through a transformer block. Why divide attention scores by $\sqrt{d_k}$?
- Compare MHA, MQA, and GQA. Why do most open models use GQA?
- What is RoPE, and how do you extend a model's context length?
- What is a mixture-of-experts model? Distinguish active and total parameters.

**Training and post-training**

- Compare SFT, DPO, GRPO, and RLVR in terms of data, extra models, and when to use each.
- Why does GRPO drop the value model, and how does it estimate advantage?
- What is LoRA? When would you choose QLoRA, and when full fine-tuning?
- How would you detect and reduce reward hacking?

**Inference**

- What is the KV cache? Estimate its memory for a given model, batch size, and context length.
- How does speculative decoding speed up generation without changing the output distribution?
- Explain continuous batching and why it improves throughput.
- Explain INT8/INT4 and FP8 quantization and their accuracy and latency trade-offs.

**Applications, agents, and evaluation**

- When would you choose RAG, fine-tuning, or long context?
- How do you evaluate a RAG system end to end? How do you validate an LLM judge?
- When should you use a fixed workflow instead of an autonomous agent?
- How do you stop an agent from looping, overspending, or taking unsafe actions?

**Multimodal**

- How does a VLM combine a vision encoder with an LLM?
- Compare diffusion and autoregressive generation. What are classifier-free guidance and flow matching?

## Learning resources

See [GenAI Learning Resources](../genai-resources.md) for courses and repositories.
