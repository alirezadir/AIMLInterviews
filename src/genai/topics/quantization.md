# Quantization for LLMs

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> Quantization stores weights, activations, or the KV cache in fewer bits to cut memory and speed up inference; interviewers ask about it because it is the first lever for serving cost and it forces you to reason about memory bandwidth, outliers, and accuracy.

## What it is

An LLM in BF16 uses 2 bytes per parameter, so a 70B model needs about 140 GB for weights alone. Quantizing to 8 or 4 bits shrinks that by 2 to 4 times. During decoding, each token must read all the weights from memory, so fewer bytes per weight usually means proportionally faster tokens.

You can quantize after training (post-training quantization, PTQ) or simulate quantization during training so the model learns to tolerate it (quantization-aware training, QAT). PTQ is cheap and standard for LLMs. QAT recovers more accuracy at very low bit widths.

## The algorithm

**Affine (uniform) quantization** of a tensor $x$ to $b$ bits with scale $s$ and zero-point $z$:

$$
q = \mathrm{clamp}\left(\mathrm{round}(x / s) + z,\; q_{\min},\; q_{\max}\right), \qquad \hat{x} = s\,(q - z)
$$

For symmetric INT8, $z = 0$ and $s = \max|x| / 127$.

1. **Pick the format.** INT8 or INT4 integers, FP8 (E4M3 or E5M2, native on Hopper and later), or block-scaled FP4 (MXFP4, NVFP4 on Blackwell).
2. **Pick the granularity.** Per-tensor is one scale. Per-channel is one scale per output row of $W$ of shape `(d_out, d_in)`. Per-group is one scale per block of, for example, 128 input elements, giving scales of shape `(d_out, d_in / 128)`. Finer granularity means less error and more scale overhead.
3. **Pick what to quantize.**
   - Weight-only (for example W4A16): weights are dequantized inside the matmul kernel. This helps memory-bound decoding at small batch sizes.
   - Weights and activations (W8A8 INT8 or FP8): the matmul runs in low precision. This helps compute-bound prefill and large-batch serving.
   - KV cache (FP8 or INT8, sometimes 4-bit): this allows longer contexts and more concurrent requests.
4. **Calibrate** on a few hundred representative samples to set scales, or to run an error-correcting method:
   - **GPTQ:** quantize one layer at a time to minimize $\|WX - \hat{W}X\|^2$. It quantizes columns in order and uses the inverse Hessian $H = 2XX^\top$ to update the remaining columns and compensate for the error.
   - **AWQ:** a small fraction of weight channels matter most, and they line up with large activations. AWQ scales those channels up before quantizing, and folds the inverse scale into the previous operation. No back-propagation is needed.
   - **SmoothQuant:** for W8A8, it moves activation outliers into the weights with a per-channel scale so both are easy to quantize.

**Outliers.** Beyond a few billion parameters, a few hidden dimensions carry activations 10 to 100 times larger than the rest. Per-tensor activation quantization then crushes all the small values. Fixes include mixed-precision decomposition (LLM.int8()), smoothing (SmoothQuant), and rotations (QuaRot, SpinQuant) that spread outliers across dimensions.

**QAT** inserts "fake quantize" ops (quantize then dequantize) in the forward pass and uses the straight-through estimator for gradients through `round`.

## What you should be able to write

- Symmetric and asymmetric quantize and dequantize functions, per-tensor and per-group, plus the reconstruction error.
- A W8 or W4 linear layer that stores `int8` weights and scales and dequantizes in the forward pass.
- A memory calculation for weights plus KV cache at a given precision, batch size, and context length.
- An experiment that quantizes a small LM and reports perplexity, task accuracy, memory, and latency (AIC-ENG-055 in the [question bank](../../MLC/ai-coding.md)).

## Key trade-offs and focus points

- **Bits versus quality.** INT8 and FP8 are close to lossless for most models. 4-bit weight-only with GPTQ or AWQ at group size 128 usually loses a little. Below 4 bits, quality drops sharply without QAT.
- **Latency is not just bits.** Speedups need fused kernels (for example Marlin or FP8 GEMMs). Without them, dequantization overhead can make a quantized model slower.
- **Decode versus prefill.** Weight-only quantization helps decode (memory-bound). Activation quantization helps prefill and large batches (compute-bound).
- **Evaluation.** Perplexity hides damage. Check long-context, reasoning, code, and multilingual evals, which often degrade first.
- **KV cache.** At long context and high concurrency, the KV cache can exceed the weights in size. Quantizing it is often a bigger win than going from 8-bit to 4-bit weights.
- **Calibration data.** It should match the deployment distribution, or important channels may be mis-scaled.
- **Fine-tuned and quantized models.** QLoRA trains on a 4-bit base. Merging adapters then needs re-quantization, which adds error.

## Questions to ask the interviewer

- What hardware do we serve on, and which low-precision formats does it support natively (INT8, FP8, FP4)?
- Is the workload latency-bound at small batch or throughput-bound at large batch?
- How long are contexts, and how many concurrent requests do we expect?
- What accuracy drop is acceptable, and on which evals?
- Can we afford any retraining (QAT), or must this be post-training only?

## Common interview questions

- Explain PTQ versus QAT and when you would use each.
- Why does weight-only INT4 speed up decoding but not prefill?
- Per-channel versus per-group quantization: what is the trade-off?
- How do GPTQ and AWQ differ?
- What are activation outliers, and how do you handle them?
- How much memory does a 70B model need at BF16, FP8, and INT4, including KV cache for 32 requests at 8K context?
- When would you quantize the KV cache, and what are the risks?

## Further reading

- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)
- [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978)
- [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438)
- [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/abs/2208.07339)
