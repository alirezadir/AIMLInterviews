# <a name="ai-coding"></a><a name="ml-coding"></a> AI Coding :robot:

AI coding interviews now span language-model internals, generative-AI building blocks, agent control loops, and a smaller set of classic machine-learning implementations. This chapter keeps those skills in one evidence-vetted catalog.

The chapter has three parts:

1. [AI coding questions with answers](#1-ai-coding-questions-with-answers) — the highest-priority implementations, with tested answers.
2. [Full question bank](#2-full-question-bank) — a broader, questions-only practice catalog.
3. [PyTorch-specific example Q&A](#3-pytorch-specific-example-qa) — a separate timed mock interview for framework details.

## How to use this chapter

1. Restate the input, output, shapes, assumptions, and failure behavior.
2. Implement a correct baseline without opening the answer.
3. Test a normal case and at least one boundary or failure case.
4. Compare with the linked answer, then explain complexity and production trade-offs.
5. Target 15 minutes for **Easy**, 20–35 minutes for **Medium**, and 40–60+ minutes for **Hard** questions.

Run the Python answer tests from the repository root:

```bash
uv run --with numpy --with torch python -m unittest discover -s src/MLC/tests -p "test_*.py"
```

Without `--with torch`, the PyTorch answer tests are skipped and the NumPy answers still run.

Before coding an LLM or post-training question, read the matching [topic page](../genai/llm-fundamentals.md#deep-dive-topic-pages). Each one explains the algorithm and lists what you should be able to write.

Difficulty colors: ![Easy](./assets/difficulty-easy.svg) ![Medium](./assets/difficulty-medium.svg) ![Hard](./assets/difficulty-hard.svg)

## Evidence and tag policy

The topic tags follow TorchLeet's useful interview-oriented taxonomy where it applies: `llm-decoding`, `llm-inference`, `modern-architectures`, `alignment-training`, `gpu-systems`, and `classical-ml`. This chapter adds `agentic-ai`, `retrieval`, `evaluation`, and `pytorch` where TorchLeet does not cover the skill directly.

Every question below has at least one exact or close implementation match in a public practice catalog or a reported interview pattern:

- **TL:** [TorchLeet](https://github.com/Exorust/TorchLeet), which organizes PyTorch and LLM implementation exercises and supplies the tag vocabulary.
- **DML:** [Deep-ML](https://www.deep-ml.com/problems), a public machine-learning coding problem catalog.
- **IR-Attention:** reported attention implementation rounds at [Anthropic](https://www.inbyte.org/interview/anthropic/ml-programming-screen) and [Aleph Alpha](https://www.glassdoor.com/Interview/In-the-second-round-i-e-the-PyTorch-coding-round-the-task-was-to-implement-multi-head-causal-attention-from-scratch-Af-QTN_9123099.htm).
- **IR-Agent:** reported live agent-loop tasks summarized in an [Anthropic agent-coding report](https://aceoffer.app/interviews/anthropic/agent-coding) and an [OpenAI applied-engineering report](https://www.reddit.com/r/FAANGJobs/comments/1w6cjej/openai_applied_engineering_interview/).
- **IR-PyTorch:** a reported [broken PyTorch pipeline and training-loop round](https://www.reddit.com/r/computervision/comments/1qmwvwl/ml_engineer_pytorch_interview/).

An evidence label means the implementation primitive or interview pattern matches the source; it does not prove that a company currently uses this exact wording. Company names are therefore omitted unless a linked report describes essentially the same task. Prompts and answers here are original summaries, not copies of third-party wording.

## 1. AI coding questions with answers

### LLMs

These questions cover tokenization, attention, batching, decoding, and inference state.

| ID | Problem | Difficulty | Tags | Evidence | Answer |
| --- | --- | --- | --- | --- | --- |
| AIC-LLM-001 | TF-IDF | ![Medium](./assets/difficulty-medium.svg) | `nlp`, `retrieval` | [DML #60](https://www.deep-ml.com/problems/60) | [Python](./problems/language_models/tfidf.py) |
| AIC-LLM-002 | Scaled dot-product attention | ![Medium](./assets/difficulty-medium.svg) | `attention`, `modern-architectures` | [DML #53](https://www.deep-ml.com/problems/53), IR-Attention | [Python](./problems/language_models/scaled_dot_product_attention.py) |
| AIC-LLM-003 | Learn and apply byte-pair encoding | ![Easy](./assets/difficulty-easy.svg) | `tokenization`, `llm-foundations` | TL, [DML #380](https://www.deep-ml.com/problems/380) | [Python](./problems/language_models/byte_pair_encoding.py) |
| AIC-LLM-004 | Build a causal attention mask | ![Easy](./assets/difficulty-easy.svg) | `attention`, `masking` | TL, IR-Attention | [Python](./problems/language_models/causal_attention_mask.py) |
| AIC-LLM-005 | Sinusoidal positional encoding | ![Easy](./assets/difficulty-easy.svg) | `position`, `modern-architectures` | TL | [Python](./problems/language_models/sinusoidal_position_encoding.py) |
| AIC-LLM-006 | Temperature, top-k, and top-p sampling | ![Medium](./assets/difficulty-medium.svg) | `llm-decoding`, `probability` | TL | [Python](./problems/language_models/top_k_top_p_sampling.py) |
| AIC-LLM-007 | Append-only KV cache | ![Medium](./assets/difficulty-medium.svg) | `llm-inference`, `attention` | TL, [DML #376](https://www.deep-ml.com/problems/376) | [Python](./problems/language_models/kv_cache.py) |
| AIC-LLM-008 | Pad variable-length token batches | ![Medium](./assets/difficulty-medium.svg) | `batching`, `masking`, `pytorch` | TL/PyTorch pattern | [Python](./problems/language_models/padded_batches.py) |
| AIC-LLM-009 | Multi-head attention | ![Hard](./assets/difficulty-hard.svg) | `attention`, `modern-architectures`, `pytorch` | TL, IR-Attention | [PyTorch](./problems/language_models/multi_head_attention.py) |
| AIC-LLM-010 | Grouped-query attention | ![Hard](./assets/difficulty-hard.svg) | `attention`, `llm-inference`, `pytorch` | TL | [PyTorch](./problems/language_models/grouped_query_attention.py) |
| AIC-LLM-011 | RMS normalization | ![Medium](./assets/difficulty-medium.svg) | `normalization`, `llm-foundations`, `pytorch` | TL | [PyTorch](./problems/language_models/rms_norm.py) |
| AIC-LLM-012 | Rotary positional embeddings (RoPE) | ![Hard](./assets/difficulty-hard.svg) | `position`, `modern-architectures`, `pytorch` | TL | [PyTorch](./problems/language_models/rotary_embedding.py) |
| AIC-LLM-013 | Beam search with length normalization | ![Hard](./assets/difficulty-hard.svg) | `llm-decoding`, `search`, `pytorch` | TL | [PyTorch](./problems/language_models/beam_search.py) |
| AIC-LLM-015 | Speculative decoding acceptance step | ![Hard](./assets/difficulty-hard.svg) | `llm-inference`, `decoding`, `pytorch` | TL | [PyTorch](./problems/language_models/speculative_decoding.py) |
| AIC-LLM-020 | Mini decoder-only transformer LM | ![Hard](./assets/difficulty-hard.svg) | `llm-foundations`, `pytorch` | TL | [PyTorch](./problems/language_models/mini_transformer_lm.py) |

### Generative AI

These questions focus on adaptation, alignment, retrieval, multimodal learning, and diffusion.

| ID | Problem | Difficulty | Tags | Evidence | Answer |
| --- | --- | --- | --- | --- | --- |
| AIC-GEN-001 | LoRA update for a linear layer | ![Medium](./assets/difficulty-medium.svg) | `alignment-training`, `low-rank` | TL, [DML #222](https://www.deep-ml.com/problems/222) | [Python](./problems/genai/lora_linear.py) |
| AIC-GEN-002 | Symmetric contrastive loss | ![Medium](./assets/difficulty-medium.svg) | `modern-architectures`, `InfoNCE` | TL, [DML #384](https://www.deep-ml.com/problems/384) | [Python](./problems/genai/contrastive_loss.py) |
| AIC-GEN-003 | Exact cosine top-k retrieval for RAG | ![Medium](./assets/difficulty-medium.svg) | `retrieval`, `embeddings`, `ranking` | TL retrieval pattern | [Python](./problems/genai/rag_retrieval.py) |
| AIC-GEN-004 | Direct Preference Optimization loss | ![Hard](./assets/difficulty-hard.svg) | `alignment-training`, `preference-learning` | TL | [Python](./problems/genai/dpo_loss.py) |
| AIC-GEN-005 | Classifier-free guidance combination | ![Easy](./assets/difficulty-easy.svg) | `modern-architectures`, `diffusion` | TL, [DML #397](https://www.deep-ml.com/problems/397) | [Python](./problems/genai/classifier_free_guidance.py) |
| AIC-GEN-009 | PPO clipped objective for RLHF | ![Hard](./assets/difficulty-hard.svg) | `alignment-training`, `preference-learning`, `pytorch` | TL | [PyTorch](./problems/genai/ppo_clip_loss.py) |
| AIC-GEN-010 | GRPO group-relative advantages and loss | ![Hard](./assets/difficulty-hard.svg) | `alignment-training`, `preference-learning`, `pytorch` | TL | [PyTorch](./problems/genai/grpo_advantages.py) |
| AIC-GEN-011 | SFT batch with response-only loss masking | ![Medium](./assets/difficulty-medium.svg) | `alignment-training`, `masking`, `pytorch` | TL pattern | [PyTorch](./problems/genai/sft_masked_loss.py) |

### Agentic AI

These questions test the deterministic application code around a model: schemas, tool dispatch, budgets, retries, state, and termination.

| ID | Problem | Difficulty | Tags | Evidence | Answer |
| --- | --- | --- | --- | --- | --- |
| AIC-AGT-001 | Validate JSON tool arguments | ![Easy](./assets/difficulty-easy.svg) | `agentic-ai`, `tools`, `schema` | IR-Agent | [Python](./problems/agentic_ai/tool_argument_validation.py) |
| AIC-AGT-002 | Permission-aware tool registry | ![Medium](./assets/difficulty-medium.svg) | `agentic-ai`, `tools`, `permissions` | IR-Agent | [Python](./problems/agentic_ai/tool_registry.py) |
| AIC-AGT-003 | Planner/executor boundary | ![Medium](./assets/difficulty-medium.svg) | `agentic-ai`, `orchestration`, `tracing` | IR-Agent pattern | [Python](./problems/agentic_ai/planner_executor.py) |
| AIC-AGT-004 | Retry with idempotency | ![Medium](./assets/difficulty-medium.svg) | `agentic-ai`, `reliability`, `side-effects` | IR-Agent pattern | [Python](./problems/agentic_ai/retry_with_idempotency.py) |
| AIC-AGT-005 | Sliding-window conversation memory | ![Medium](./assets/difficulty-medium.svg) | `agentic-ai`, `memory`, `token-budget` | IR-Agent pattern | [Python](./problems/agentic_ai/sliding_window_memory.py) |
| AIC-AGT-006 | Bounded agent tool-use loop | ![Hard](./assets/difficulty-hard.svg) | `agentic-ai`, `tools`, `termination` | IR-Agent | [Python](./problems/agentic_ai/bounded_agent_loop.py) |

### Classic ML — less frequent

Classic ML implementation questions still appear, but candidates targeting current AI engineering roles should prioritize the three tracks above first.

| ID | Problem | Difficulty | Tags | Evidence | Answer |
| --- | --- | --- | --- | --- | --- |
| AIC-ML-001 | Numerically stable softmax and cross-entropy | ![Easy](./assets/difficulty-easy.svg) | `classical-ml`, `numerical-stability` | TL, [DML #23](https://www.deep-ml.com/problems/23) | [Python](./problems/classic_ml/softmax_cross_entropy.py) |
| AIC-ML-002 | Linear regression with gradient descent | ![Medium](./assets/difficulty-medium.svg) | `classical-ml`, `optimization` | TL, [DML #15](https://www.deep-ml.com/problems/15) | [Python](./problems/classic_ml/linear_regression.py) · [Notebook](./notebooks/linear_regression_md.ipynb) |
| AIC-ML-003 | Logistic regression with gradient descent | ![Hard](./assets/difficulty-hard.svg) | `classical-ml`, `classification` | TL, [DML #106](https://www.deep-ml.com/problems/106) | [Python](./problems/classic_ml/logistic_regression.py) · [Notebook](./notebooks/logistic_regression_md.ipynb) |
| AIC-ML-004 | k-nearest neighbors | ![Medium](./assets/difficulty-medium.svg) | `classical-ml`, `distance` | TL, [DML #173](https://www.deep-ml.com/problems/173) | [Python](./problems/classic_ml/knn.py) · [Notebook](./notebooks/k_nearest_neighbors.ipynb) |
| AIC-ML-005 | k-means clustering | ![Medium](./assets/difficulty-medium.svg) | `classical-ml`, `clustering` | TL, [DML #17](https://www.deep-ml.com/problems/17) | [Python](./problems/classic_ml/kmeans.py) · [Notebook](./notebooks/k_means_2.ipynb) |
| AIC-ML-006 | Decision-tree split | ![Medium](./assets/difficulty-medium.svg) | `classical-ml`, `trees` | [DML #138](https://www.deep-ml.com/problems/138) | [Python](./problems/classic_ml/decision_tree_split.py) · [Notebook](./notebooks/decision_tree.ipynb) |
| AIC-ML-007 | Principal component analysis | ![Medium](./assets/difficulty-medium.svg) | `classical-ml`, `linear-algebra` | [DML #19](https://www.deep-ml.com/problems/19) | [Python](./problems/classic_ml/pca.py) |
| AIC-ML-008 | 2D convolution | ![Medium](./assets/difficulty-medium.svg) | `deep-learning`, `computer-vision` | [DML #41](https://www.deep-ml.com/problems/41) | [Python](./problems/classic_ml/conv2d.py) · [Notebook](./notebooks/convolution.ipynb) |
| AIC-ML-009 | Binary metrics and ROC-AUC | ![Medium](./assets/difficulty-medium.svg) | `evaluation`, `ranking` | DML evaluation pattern | [Python](./problems/classic_ml/binary_metrics_roc_auc.py) |
| AIC-ML-010 | Reservoir sampling | ![Medium](./assets/difficulty-medium.svg) | `sampling`, `streaming` | [DML #1145](https://www.deep-ml.com/problems/1145) | [Python](./problems/classic_ml/reservoir_sampling.py) |
| AIC-ML-011 | Linear SVM and hinge loss | ![Medium](./assets/difficulty-medium.svg) | `classical-ml`, `margin-methods` | [DML #21](https://www.deep-ml.com/problems/21) | [Notebook](./notebooks/svm.ipynb) |
| AIC-ML-012 | Perceptron learning rule | ![Easy](./assets/difficulty-easy.svg) | `classical-ml`, `online-learning` | DML neural-learning pattern | [Notebook](./notebooks/perceptron.ipynb) |
| AIC-ML-013 | Feedforward network and backpropagation | ![Hard](./assets/difficulty-hard.svg) | `deep-learning`, `gradients` | [DML #25](https://www.deep-ml.com/problems/25) | [Notebook](./notebooks/feedforward.ipynb) |
| AIC-ML-014 | Multiclass metrics and macro averaging | ![Medium](./assets/difficulty-medium.svg) | `evaluation`, `class-imbalance` | DML evaluation pattern | [Python](./problems/classic_ml/multiclass_metrics.py) |
| AIC-ML-015 | Multinomial Naive Bayes for text | ![Medium](./assets/difficulty-medium.svg) | `classical-ml`, `nlp` | [DML #817](https://www.deep-ml.com/problems/817) | [Python](./problems/classic_ml/multinomial_naive_bayes.py) |
| AIC-ML-016 | Matrix factorization for recommendations | ![Medium](./assets/difficulty-medium.svg) | `classical-ml`, `recommendation` | DML factorization pattern | [Python](./problems/classic_ml/matrix_factorization.py) |
| AIC-ML-017 | Gradient-boosting residual step | ![Hard](./assets/difficulty-hard.svg) | `classical-ml`, `ensembles` | [DML #344](https://www.deep-ml.com/problems/344) | [Python](./problems/classic_ml/gradient_boosting_step.py) |
| AIC-ML-018 | Train/validation/test split without leakage | ![Easy](./assets/difficulty-easy.svg) | `data-preprocessing`, `reproducibility` | [DML #1058](https://www.deep-ml.com/problems/1058) | [Python](./problems/classic_ml/dataset_split.py) |
| AIC-ML-019 | Feature standardization with training statistics | ![Easy](./assets/difficulty-easy.svg) | `data-preprocessing`, `leakage` | [DML #16](https://www.deep-ml.com/problems/16) | [Python](./problems/classic_ml/feature_standardization.py) |
| AIC-ML-020 | Missing values and unseen categories | ![Medium](./assets/difficulty-medium.svg) | `data-preprocessing`, `categorical-data` | DML preprocessing pattern | [Python](./problems/classic_ml/categorical_preprocessing.py) |
| AIC-ML-021 | Uniform, weighted, and stratified sampling | ![Medium](./assets/difficulty-medium.svg) | `sampling`, `class-imbalance` | DML sampling pattern | [Python](./problems/classic_ml/sampling_strategies.py) |
| AIC-ML-022 | Sample-weighted losses and streaming metrics | ![Medium](./assets/difficulty-medium.svg) | `evaluation`, `streaming` | DML evaluation pattern | [Python](./problems/classic_ml/streaming_weighted_mean.py) |

## 2. Full question bank

This bank contains questions only. The IDs above stay stable here; new questions continue the same track-specific sequence. Framework-neutral wording is preferred, while `pytorch` marks exercises where tensor/autograd details are the point. The former PyTorch banks were merged here, deduplicated, and vetted; generic syntax trivia, behavioral prompts, and obsolete `Tensor`-versus-`Variable` material were excluded.

### LLMs and inference

| ID | Question | Difficulty | Tags | Evidence |
| --- | --- | --- | --- | --- |
| AIC-LLM-001 | Implement TF-IDF for a query and corpus. | Medium | `nlp`, `retrieval` | DML |
| AIC-LLM-002 | Implement scaled dot-product attention with stable softmax and masks. | Medium | `attention`, `modern-architectures` | DML, IR-Attention |
| AIC-LLM-003 | Learn BPE merges and encode unseen words deterministically. | Easy | `tokenization`, `llm-foundations` | TL, DML |
| AIC-LLM-004 | Construct causal and padding masks with explicit Boolean semantics. | Easy | `attention`, `masking` | TL, IR-Attention |
| AIC-LLM-005 | Implement sinusoidal positional encodings, including odd widths. | Easy | `position`, `modern-architectures` | TL |
| AIC-LLM-006 | Implement temperature, top-k, and top-p sampling. | Medium | `llm-decoding`, `probability` | TL |
| AIC-LLM-007 | Implement an append-only KV cache for prefill and decode. | Medium | `llm-inference`, `attention` | TL, DML |
| AIC-LLM-008 | Pad variable-length token sequences and return a validity mask. | Medium | `batching`, `masking`, `pytorch` | TL/PyTorch pattern |
| AIC-LLM-009 | Implement multi-head attention and preserve all head/batch dimensions. | Hard | `attention`, `modern-architectures`, `pytorch` | TL, IR-Attention |
| AIC-LLM-010 | Implement grouped-query attention and explain KV-memory savings. | Hard | `attention`, `llm-inference` | TL |
| AIC-LLM-011 | Implement RMS normalization and compare it with LayerNorm. | Medium | `normalization`, `llm-foundations` | TL |
| AIC-LLM-012 | Implement rotary positional embeddings for batched Q/K tensors. | Hard | `position`, `modern-architectures` | TL |
| AIC-LLM-013 | Implement beam search with length normalization and completed beams. | Hard | `llm-decoding`, `search` | TL |
| AIC-LLM-014 | Implement sliding-window attention and verify its receptive field. | Medium | `attention`, `modern-architectures` | TL |
| AIC-LLM-015 | Implement speculative decoding with an exact acceptance rule. | Hard | `llm-inference`, `decoding` | TL |
| AIC-LLM-016 | Design the scheduler state for continuous batching. | Hard | `llm-inference`, `systems` | TL |
| AIC-LLM-017 | Implement a sparse mixture-of-experts router with capacity limits. | Hard | `modern-architectures`, `routing` | TL, DML |
| AIC-LLM-018 | Add gradient checkpointing and verify gradient parity. | Hard | `alignment-training`, `memory` | TL |
| AIC-LLM-019 | Estimate model, KV-cache, and activation memory for inference. | Medium | `llm-inference`, `gpu-systems` | TL/DML pattern |
| AIC-LLM-020 | Implement a small transformer language-model forward pass. | Hard | `llm-foundations`, `pytorch` | TL |
| AIC-LLM-021 | Implement tiled attention with an online softmax, as in FlashAttention. | Hard | `attention`, `gpu-systems` | TL |
| AIC-LLM-022 | Implement ring attention by passing KV blocks between devices. | Hard | `attention`, `gpu-systems`, `distributed` | TL |
| AIC-LLM-023 | Write a fused row-wise softmax kernel in Triton and benchmark it. | Hard | `gpu-systems`, `performance` | TL |
| AIC-LLM-024 | Implement a selective state-space (Mamba-style) scan. | Hard | `modern-architectures`, `sequence-models` | TL |
| AIC-LLM-025 | Build a minimal inference engine with prefill, decode, and a KV cache. | Hard | `llm-inference`, `systems` | TL |
| AIC-LLM-026 | Extract sentence embeddings from a decoder LLM and compare pooling strategies. | Medium | `embeddings`, `retrieval`, `pytorch` | TL |
| AIC-LLM-027 | Implement 2D positional embeddings for image patches. | Medium | `position`, `vision`, `modern-architectures` | TL |

### Generative AI

| ID | Question | Difficulty | Tags | Evidence |
| --- | --- | --- | --- | --- |
| AIC-GEN-001 | Implement the LoRA update for a linear layer. | Medium | `alignment-training`, `low-rank` | TL, DML |
| AIC-GEN-002 | Implement symmetric contrastive loss with in-batch negatives. | Medium | `modern-architectures`, `InfoNCE` | TL, DML |
| AIC-GEN-003 | Implement exact cosine top-k retrieval for a small RAG corpus. | Medium | `retrieval`, `embeddings` | TL retrieval pattern |
| AIC-GEN-004 | Implement DPO loss from policy and reference log probabilities. | Hard | `alignment-training`, `preference-learning` | TL |
| AIC-GEN-005 | Combine conditional and unconditional predictions for classifier-free guidance. | Easy | `modern-architectures`, `diffusion` | TL, DML |
| AIC-GEN-006 | Implement DDPM forward noising and one reverse denoising step. | Hard | `modern-architectures`, `diffusion` | TL |
| AIC-GEN-007 | Implement DDIM sampling and explain the determinism trade-off. | Hard | `modern-architectures`, `diffusion` | TL |
| AIC-GEN-008 | Implement a knowledge-distillation loss with temperature scaling. | Medium | `modern-architectures`, `distillation` | TL |
| AIC-GEN-009 | Implement PPO's clipped objective for an RLHF minibatch. | Hard | `alignment-training`, `preference-learning` | TL |
| AIC-GEN-010 | Implement a GRPO-style grouped advantage calculation. | Hard | `alignment-training`, `preference-learning` | TL |
| AIC-GEN-011 | Implement a supervised fine-tuning batch with response-only loss masking. | Medium | `alignment-training`, `masking` | TL pattern |
| AIC-GEN-012 | Implement a ViT patch embedding and masked-autoencoder masking step. | Hard | `modern-architectures`, `vision` | TL |

### Agentic AI

| ID | Question | Difficulty | Tags | Evidence |
| --- | --- | --- | --- | --- |
| AIC-AGT-001 | Validate model-produced JSON arguments against a tool schema. | Easy | `agentic-ai`, `tools`, `schema` | IR-Agent |
| AIC-AGT-002 | Build a tool registry that checks names, signatures, and permissions. | Medium | `agentic-ai`, `tools`, `permissions` | IR-Agent |
| AIC-AGT-003 | Separate planner output from executor state and trace each step. | Medium | `agentic-ai`, `orchestration`, `tracing` | IR-Agent pattern |
| AIC-AGT-004 | Retry a transient tool failure without duplicating side effects. | Medium | `agentic-ai`, `reliability`, `idempotency` | IR-Agent pattern |
| AIC-AGT-005 | Enforce a token budget while preserving pinned instructions and recent turns. | Medium | `agentic-ai`, `memory`, `token-budget` | IR-Agent pattern |
| AIC-AGT-006 | Implement a bounded model/tool loop that returns a final answer or typed stop reason. | Hard | `agentic-ai`, `tools`, `termination` | IR-Agent |
| AIC-AGT-007 | Extend a single-tool agent to handle multiple sequential tool calls. | Hard | `agentic-ai`, `tools`, `orchestration` | IR-Agent |
| AIC-AGT-008 | Detect repeated identical tool calls and terminate an unproductive loop. | Medium | `agentic-ai`, `termination`, `reliability` | IR-Agent pattern |
| AIC-AGT-009 | Record an agent trace that separates model proposals, approvals, calls, and results. | Medium | `agentic-ai`, `observability`, `tools` | IR-Agent pattern |
| AIC-AGT-010 | Test an agent loop with a scripted fake model and deterministic tool failures. | Medium | `agentic-ai`, `testing`, `reliability` | IR-Agent pattern |

### Classic ML — less frequent

| ID | Question | Difficulty | Tags | Evidence |
| --- | --- | --- | --- | --- |
| AIC-ML-001 | Implement numerically stable softmax and cross-entropy. | Easy | `classical-ml`, `numerical-stability` | TL, DML |
| AIC-ML-002 | Fit linear regression with vectorized gradient descent. | Medium | `classical-ml`, `optimization` | TL, DML |
| AIC-ML-003 | Fit logistic regression with stable binary cross-entropy. | Hard | `classical-ml`, `classification` | TL, DML |
| AIC-ML-004 | Implement k-nearest-neighbor prediction and deterministic tie-breaking. | Medium | `classical-ml`, `distance` | TL, DML |
| AIC-ML-005 | Implement k-means with empty-cluster handling. | Medium | `classical-ml`, `clustering` | TL, DML |
| AIC-ML-006 | Find the best decision-tree split by weighted Gini impurity. | Medium | `classical-ml`, `trees` | DML |
| AIC-ML-007 | Implement PCA with centered data and ordered components. | Medium | `classical-ml`, `linear-algebra` | DML |
| AIC-ML-008 | Implement 2D cross-correlation with padding and stride. | Medium | `deep-learning`, `computer-vision` | DML |
| AIC-ML-009 | Compute binary metrics and ROC-AUC with tied scores. | Medium | `evaluation`, `ranking` | DML pattern |
| AIC-ML-010 | Implement reservoir sampling over a stream of unknown length. | Medium | `sampling`, `streaming` | DML |
| AIC-ML-011 | Implement hinge loss and one linear-SVM update. | Medium | `classical-ml`, `margin-methods` | DML |
| AIC-ML-012 | Implement the perceptron update rule. | Easy | `classical-ml`, `online-learning` | DML pattern |
| AIC-ML-013 | Implement a feedforward network and backpropagation. | Hard | `deep-learning`, `gradients` | DML |
| AIC-ML-014 | Compute multiclass micro, macro, and weighted metrics. | Medium | `evaluation`, `class-imbalance` | DML pattern |
| AIC-ML-015 | Implement multinomial Naive Bayes in log space. | Medium | `classical-ml`, `nlp` | DML |
| AIC-ML-016 | Implement low-rank matrix factorization over observed ratings. | Medium | `classical-ml`, `recommendation` | DML pattern |
| AIC-ML-017 | Implement one gradient-boosting residual-fitting step. | Hard | `classical-ml`, `ensembles` | DML |
| AIC-ML-018 | Split data reproducibly without leakage. | Easy | `data-preprocessing`, `reproducibility` | DML |
| AIC-ML-019 | Standardize validation data with training-only statistics. | Easy | `data-preprocessing`, `leakage` | DML |
| AIC-ML-020 | Encode missing values and unseen categories with frozen state. | Medium | `data-preprocessing`, `categorical-data` | DML pattern |
| AIC-ML-021 | Implement uniform, weighted, and stratified sampling. | Medium | `sampling`, `class-imbalance` | DML pattern |
| AIC-ML-022 | Merge sample-weighted streaming metric state. | Medium | `evaluation`, `streaming` | DML pattern |

### AI engineering and PyTorch

| ID | Question | Difficulty | Tags | Evidence |
| --- | --- | --- | --- | --- |
| AIC-ENG-001 | Normalize tensor rows without loops while preserving dtype and device. | Easy | `pytorch`, `tensor-operations` | TL/PyTorch pattern |
| AIC-ENG-002 | Implement a custom Dataset and DataLoader for structured records. | Medium | `pytorch`, `data-loading` | TL |
| AIC-ENG-003 | Write a collator for variable-length examples and masks. | Medium | `pytorch`, `batching` | TL/PyTorch pattern |
| AIC-ENG-004 | Implement a complete training epoch with correct gradient handling. | Medium | `pytorch`, `training` | TL, IR-PyTorch |
| AIC-ENG-005 | Implement evaluation with correct mode, inference context, and weighted loss. | Medium | `pytorch`, `evaluation` | TL, IR-PyTorch |
| AIC-ENG-006 | Add mixed precision and place gradient clipping in the correct order. | Medium | `pytorch`, `training`, `gpu-systems` | TL |
| AIC-ENG-007 | Save and restore model, optimizer, scheduler, scaler, and RNG state. | Hard | `pytorch`, `checkpointing`, `reproducibility` | TL |
| AIC-ENG-008 | Implement a custom autograd function and validate it numerically. | Hard | `pytorch`, `autograd`, `testing` | TL |
| AIC-ENG-009 | Diagnose a broken pipeline spanning data, model, loss, and optimizer. | Hard | `pytorch`, `debugging`, `training` | IR-PyTorch |
| AIC-ENG-010 | Find a retained-computation-graph memory leak in a training loop. | Hard | `pytorch`, `debugging`, `memory` | IR-PyTorch pattern |
| AIC-ENG-011 | Benchmark a tensor operation without introducing accidental synchronization. | Medium | `pytorch`, `performance`, `gpu-systems` | TL |
| AIC-ENG-012 | Implement an RNN or LSTM from scratch and check hidden-state shapes. | Hard | `pytorch`, `sequence-models` | TL |
| AIC-ENG-013 | Implement a CNN and verify parameter initialization and output shapes. | Medium | `pytorch`, `computer-vision` | TL |
| AIC-ENG-014 | Freeze and unfreeze a pretrained backbone without stale optimizer groups. | Medium | `pytorch`, `fine-tuning` | TL/PyTorch pattern |
| AIC-ENG-015 | Verify that evaluation does not change parameters or BatchNorm buffers. | Medium | `pytorch`, `testing`, `evaluation` | IR-PyTorch pattern |
| AIC-ENG-016 | Split a sequence into batches with an explicit final-batch policy. | Easy | `python`, `batching` | DML/PyTorch pattern |
| AIC-ENG-017 | Stream and transform records lazily from a dataset larger than memory. | Medium | `python`, `data-loading` | DML/PyTorch pattern |
| AIC-ENG-018 | Flatten and reconstruct a nested model configuration without key collisions. | Medium | `python`, `configuration` | PyTorch practice pattern |
| AIC-ENG-019 | Merge metric dictionaries using sample-count weighting. | Medium | `evaluation`, `streaming` | DML evaluation pattern |
| AIC-ENG-020 | Build a safe registry for losses, optimizers, and preprocessing functions. | Easy | `python`, `configuration`, `pytorch` | TL/PyTorch pattern |
| AIC-ENG-021 | Make a stochastic utility reproducible without mutable global state. | Medium | `reproducibility`, `testing` | TL/PyTorch pattern |
| AIC-ENG-022 | Accept NumPy arrays or tensors under one explicit conversion and return contract. | Medium | `numpy`, `pytorch`, `api-design` | DML/PyTorch pattern |
| AIC-ENG-023 | Compute a masked mean for `[B, T, D]` values and a `[B, T]` mask. | Medium | `pytorch`, `tensor-operations`, `masking` | DML/PyTorch pattern |
| AIC-ENG-024 | Compute pairwise cosine similarity for two embedding matrices. | Easy | `pytorch`, `embeddings`, `retrieval` | TL retrieval pattern |
| AIC-ENG-025 | Compute top-k correctness without a loop over examples. | Easy | `pytorch`, `evaluation`, `tensor-operations` | DML/PyTorch pattern |
| AIC-ENG-026 | Implement one-hot encoding with validated label ranges. | Easy | `pytorch`, `tensor-operations` | DML/PyTorch pattern |
| AIC-ENG-027 | Build label-smoothed targets and state the smoothing convention. | Easy | `pytorch`, `losses` | DML/PyTorch pattern |
| AIC-ENG-028 | Accumulate a multiclass confusion matrix without storing all predictions. | Medium | `pytorch`, `evaluation`, `streaming` | DML evaluation pattern |
| AIC-ENG-029 | Gather one class score per example from a `[B, C]` tensor. | Easy | `pytorch`, `tensor-operations` | TL/PyTorch pattern |
| AIC-ENG-030 | Fix a noncontiguous-tensor failure involving `view`, `reshape`, and strides. | Medium | `pytorch`, `tensor-operations`, `debugging` | TL/PyTorch pattern |
| AIC-ENG-031 | Explain and fix an in-place operation that breaks autograd. | Medium | `pytorch`, `autograd`, `debugging` | TL |
| AIC-ENG-032 | Demonstrate the storage and graph differences among `detach`, `clone`, and `no_grad`. | Easy | `pytorch`, `autograd` | TL/PyTorch pattern |
| AIC-ENG-033 | Implement fitted `transform` and `inverse_transform` standardization with saved state. | Medium | `pytorch`, `data-preprocessing` | DML, IR-PyTorch pattern |
| AIC-ENG-034 | Normalize image batches with per-channel statistics and explicit range assumptions. | Easy | `pytorch`, `computer-vision`, `data-preprocessing` | TL |
| AIC-ENG-035 | Fit imputation state without validation or inference leakage. | Medium | `data-preprocessing`, `leakage` | DML, IR-PyTorch pattern |
| AIC-ENG-036 | Handle unseen categories at inference without changing the trained vocabulary. | Medium | `data-preprocessing`, `categorical-data` | DML preprocessing pattern |
| AIC-ENG-037 | Seed stochastic augmentation correctly across DataLoader workers and epochs. | Medium | `pytorch`, `data-loading`, `reproducibility` | TL/PyTorch pattern |
| AIC-ENG-038 | Profile why additional DataLoader workers can reduce throughput. | Medium | `pytorch`, `data-loading`, `performance` | TL/PyTorch pattern |
| AIC-ENG-039 | Implement a streaming metric with `update`, `compute`, and `reset`. | Medium | `evaluation`, `streaming`, `pytorch` | DML evaluation pattern |
| AIC-ENG-040 | Implement early stopping with direction, minimum delta, patience, and checkpoint state. | Easy | `pytorch`, `training`, `checkpointing` | TL/PyTorch pattern |
| AIC-ENG-041 | Add gradient accumulation and handle the final partial accumulation group. | Medium | `pytorch`, `training`, `gpu-systems` | TL |
| AIC-ENG-042 | Place scheduler steps correctly for per-update, per-epoch, and plateau schedulers. | Medium | `pytorch`, `training`, `optimization` | TL/PyTorch pattern |
| AIC-ENG-043 | Detect a non-finite loss and coordinate the recovery decision across workers. | Medium | `pytorch`, `training`, `reliability` | IR-PyTorch pattern |
| AIC-ENG-044 | Keep one loop task-agnostic by injecting classification and regression adapters. | Hard | `pytorch`, `training`, `api-design` | PyTorch practice pattern |
| AIC-ENG-045 | Move a nested batch to a device while preserving non-tensor metadata. | Medium | `pytorch`, `tensor-operations` | TL/PyTorch pattern |
| AIC-ENG-046 | Preserve stable sample identifiers and source order through distributed prediction. | Medium | `pytorch`, `evaluation`, `distributed` | PyTorch practice pattern |
| AIC-ENG-047 | Use a tiny dataset to test whether a model can deliberately overfit. | Medium | `pytorch`, `testing`, `debugging` | IR-PyTorch pattern |
| AIC-ENG-048 | Diagnose a training loss that never changes. | Medium | `pytorch`, `debugging`, `training` | IR-PyTorch |
| AIC-ENG-049 | Diagnose validation outputs that change across identical runs. | Hard | `pytorch`, `debugging`, `reproducibility` | IR-PyTorch pattern |
| AIC-ENG-050 | Numerically check analytical or autograd gradients. | Hard | `pytorch`, `autograd`, `testing` | TL |
| AIC-ENG-051 | Verify identical predictions after checkpoint restoration. | Medium | `pytorch`, `checkpointing`, `testing` | TL/PyTorch pattern |
| AIC-ENG-052 | Implement and test a custom activation and a custom Huber loss. | Medium | `pytorch`, `autograd`, `losses` | TL |
| AIC-ENG-053 | Implement a feedforward network as both `Sequential` and a custom module. | Medium | `pytorch`, `deep-learning` | TL |
| AIC-ENG-054 | Train an autoencoder and choose a threshold for anomaly detection. | Medium | `pytorch`, `modern-architectures`, `evaluation` | TL |
| AIC-ENG-055 | Quantize a small language model and measure quality, memory, and latency changes. | Medium | `pytorch`, `llm-inference`, `performance` | TL |
| AIC-ENG-056 | Export a model and validate numerical parity in a non-Python runtime. | Hard | `pytorch`, `deployment`, `testing` | TL/PyTorch pattern |
| AIC-ENG-057 | Add distributed data parallelism and ensure metric/state reduction is correct. | Hard | `pytorch`, `distributed`, `gpu-systems` | TL, IR-Attention pattern |
| AIC-ENG-058 | Implement a small inference service with versioned preprocessing and bounded batching. | Hard | `deployment`, `llm-inference`, `reliability` | DML/TL systems pattern |
| AIC-ENG-059 | Implement a custom C++ or CUDA operation and test device/dtype/stride cases. | Hard | `pytorch`, `gpu-systems`, `autograd` | TL |
| AIC-ENG-060 | Refactor a monolithic training script into testable data, model, loop, metric, and checkpoint modules. | Medium | `pytorch`, `software-engineering`, `testing` | IR-PyTorch pattern |
| AIC-ENG-061 | Shard training with FSDP and estimate per-GPU memory for parameters, gradients, and optimizer state. | Hard | `pytorch`, `distributed`, `gpu-systems` | TL |

## 3. PyTorch-specific example Q&A

For framework-specific example questions and full reference answers, use [PyTorch-specific AI Coding: Example Questions and Answers](./pytorch-ml-coding.md). Its 60-minute mock interview covers tensor broadcasting, fitted preprocessing state, GPU-safe metrics, training/evaluation loops, and code review.

The main bank above owns the canonical question IDs and taxonomy. The PyTorch page is a worked example, not a second question bank.

## What to explain during the interview

1. State shapes, dtypes, assumptions, and expected outputs before coding.
2. Start with a correct baseline, then optimize the measured bottleneck.
3. Discuss time and space complexity, including large intermediate tensors and model state.
4. Handle numerical stability, empty inputs, invalid labels, ties, tool failures, and permission boundaries.
5. Write a normal-case test and at least one failure or boundary test.
6. Explain what changes for large datasets, accelerators, distributed execution, or production services.
