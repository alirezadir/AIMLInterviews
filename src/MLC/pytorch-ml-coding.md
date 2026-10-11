# PyTorch-specific AI Coding: Example Questions and Answers

[Back to Chapter 2: AI Coding](./ai-coding.md)

This page is the framework-specific worked example for the main AI Coding chapter. It retains one timed PyTorch mock interview with complete reference responses. The broader questions-only catalog now lives in the [AI Coding full question bank](./ai-coding.md#2-full-question-bank), so this page does not maintain a competing bank.

The answers are representative, not the only acceptable solutions. In a live interview, state assumptions, discuss trade-offs, handle edge cases, and explain how the code would be tested. Difficulty labels follow the [AI Coding rubric](./ai-coding.md#how-to-use-this-chapter).

## Contents

- [Mock interview: 60-minute session](#mock-interview-60-minute-session)

## Mock interview: 60-minute session

### 1. Tensor fundamentals — 10 minutes

#### Question

**Difficulty:** Medium

Implement the following function without Python loops:

```python
def normalize_rows(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Standardize each row to zero mean and unit variance."""
    ...
```

Requirements:

- `x` has shape `[batch_size, num_features]`.
- Preserve `x`'s device and dtype.
- Avoid division by zero.
- Do not modify `x` in place.

#### Reference response

```python
import torch


def normalize_rows(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if x.ndim != 2:
        raise ValueError(f"Expected a 2D tensor, received shape {tuple(x.shape)}")
    if not (x.is_floating_point() or x.is_complex()):
        raise TypeError("x must have a floating-point or complex dtype")

    mean = x.mean(dim=1, keepdim=True)
    std = x.std(dim=1, keepdim=True, unbiased=False).clamp_min(eps)
    return (x - mean) / std
```

The reduction uses `keepdim=True`, so the `[B, 1]` mean and standard deviation broadcast correctly across `[B, D]`. `clamp_min` makes constant rows safe; after centering, those rows become zeros. The operations are out of place and naturally remain on the input device with the input dtype.

#### Follow-up responses

1. **What should happen when a row has zero variance?** After subtracting its mean, a constant row contains only zeros. Clamping its standard deviation to `eps` therefore produces a finite all-zero output.
2. **How would this change for `[B, C, H, W]`?** For per-sample normalization, reduce over `(1, 2, 3)`. For per-channel dataset normalization, reduce over `(0, 2, 3)`. The correct dimensions depend on the intended semantics.
3. **`view`, `reshape`, `squeeze`, and `unsqueeze`?** `view` requires compatible strides, while `reshape` may return a view or allocate a copy. `squeeze` removes size-one dimensions, and `unsqueeze` inserts a size-one dimension.
4. **When can broadcasting be wrong?** A tensor shaped `[B]` may align with the last dimension of `[B, D]` instead of the batch dimension, sometimes without an error when dimensions happen to match. Make intended broadcast dimensions explicit, such as `[B, 1]`.

### 2. Batch preprocessing — 10 minutes

#### Question

**Difficulty:** Medium

Write a reusable preprocessing component that replaces non-finite values, standardizes features using training statistics, works on CPU or GPU, saves its state, and prevents validation leakage.

#### Reference response

```python
import torch
from torch import nn


class FeatureStandardizer(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(num_features))
        self.register_buffer("scale", torch.ones(num_features))
        self.register_buffer("is_fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, x: torch.Tensor) -> "FeatureStandardizer":
        if x.ndim != 2 or x.shape[1] != self.mean.numel():
            raise ValueError("Expected [batch, num_features] with the configured width")

        # Accumulate statistics in float32 for low-precision input.
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        work = torch.nan_to_num(work)
        mean = work.mean(dim=0)
        scale = work.std(dim=0, unbiased=False).clamp_min(self.eps)
        self.mean.copy_(mean.to(device=self.mean.device, dtype=self.mean.dtype))
        self.scale.copy_(scale.to(device=self.scale.device, dtype=self.scale.dtype))
        self.is_fitted.fill_(True)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not bool(self.is_fitted):
            raise RuntimeError("FeatureStandardizer must be fitted before use")
        clean = torch.nan_to_num(x)
        return (clean - self.mean.to(dtype=clean.dtype)) / self.scale.to(dtype=clean.dtype)
```

Fit the module on training data only, then call `transform`/`forward` unchanged for validation, test, and inference. Buffers are appropriate because the statistics are state but are not optimized parameters; they move with `.to(device)` and are included in `state_dict()`.

Follow-ups:

- A function is appropriate for stateless preprocessing; a class or `nn.Module` is preferable when fitted state must be saved and moved across devices.
- Statistics should be buffers, not parameters, because an optimizer should not update them.
- Low-precision inputs should use higher-precision accumulation for statistics, then cast deliberately for transformation.
- A leakage test can fit on a known training subset, alter validation values drastically, and verify that stored statistics remain unchanged.

### 3. Classification metrics — 10 minutes

#### Question

**Difficulty:** Medium

Implement binary precision, recall, and F1 from logits. Inputs may be on GPU, targets may contain only one class, no autograd graph should be created, and the result should contain Python floats.

#### Reference response

```python
import torch


@torch.inference_mode()
def binary_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float]:
    if logits.shape != targets.shape:
        raise ValueError("logits and targets must have the same shape")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")

    predictions = torch.sigmoid(logits) >= threshold
    actual = targets.bool()

    tp = (predictions & actual).sum()
    fp = (predictions & ~actual).sum()
    fn = (~predictions & actual).sum()

    def divide(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
        return torch.where(denominator > 0, numerator.float() / denominator, 0.0)

    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    f1 = divide(2 * precision * recall, precision + recall)

    return {
        "precision": precision.item(),
        "recall": recall.item(),
        "f1": f1.item(),
    }
```

Follow-ups:

- Logits are unbounded scores. Apply `sigmoid` before comparing them with a probability threshold; alternatively, convert the probability threshold to its equivalent logit threshold.
- Accuracy can hide failure on a rare positive class. Precision, recall, F1, PR-AUC, and cost-sensitive metrics often provide more useful information.
- For multiclass metrics, form class predictions with `argmax`, compute per-class TP/FP/FN, and expose micro, macro, and weighted aggregation.
- Aggregate sufficient statistics globally. Averaging a nonlinear metric such as F1 across batches generally does not equal dataset-level F1.

### 4. Training and evaluation loops — 20 minutes

#### Question

**Difficulty:** Hard

Implement one training epoch and a complete evaluation pass with correct modes, gradient handling, device placement, sample-weighted loss, empty-loader behavior, and final predictions.

#### Reference response

```python
import torch


def train_one_epoch(model, dataloader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0.0
    total_examples = 0

    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = loss_fn(outputs, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.shape[0]
        total_loss += loss.detach().item() * batch_size
        total_examples += batch_size

    if total_examples == 0:
        raise ValueError("Cannot train on an empty dataloader")
    return {"loss": total_loss / total_examples}


@torch.inference_mode()
def evaluate(model, dataloader, loss_fn, device):
    previous_mode = model.training
    model.eval()
    total_loss = 0.0
    total_examples = 0
    predictions = []
    targets_out = []

    try:
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs)
            loss = loss_fn(outputs, targets)

            batch_size = targets.shape[0]
            total_loss += loss.item() * batch_size
            total_examples += batch_size
            predictions.append(outputs.detach().cpu())
            targets_out.append(targets.detach().cpu())
    finally:
        model.train(previous_mode)

    if total_examples == 0:
        raise ValueError("Cannot evaluate an empty dataloader")

    return {
        "loss": total_loss / total_examples,
        "predictions": torch.cat(predictions),
        "targets": torch.cat(targets_out),
    }
```

This assumes `loss_fn` returns a batch mean. Multiplying by batch size and dividing by the total number of examples prevents the smaller final batch from receiving equal weight.

Follow-ups:

- `model.eval()` changes module behavior such as Dropout and BatchNorm; `inference_mode()` disables autograd bookkeeping. They solve different problems.
- Clear gradients before the forward/backward pass for the next optimizer update.
- Clip gradients after `backward()` and, with AMP, after unscaling but before `optimizer.step()`.
- AMP uses `autocast` around the forward/loss calculation and `GradScaler` for scaled backward and optimizer steps on CUDA.
- For accumulation, divide loss by the accumulation count, call `backward()` for each microbatch, and step/clear gradients only at the accumulation boundary.
- Exact resumption may require model, optimizer, scheduler, scaler, epoch/step, sampler position, configuration, and Python/NumPy/PyTorch RNG states.

### 5. Code review and debugging — 10 minutes

#### Question

**Difficulty:** Medium

Review the following code:

```python
def evaluate(model, loader):
    model.train()
    losses = []

    for x, y in loader:
        prediction = model(x)
        loss = torch.nn.CrossEntropyLoss()(prediction, y)
        losses.append(loss)

    return torch.tensor(losses).mean().item()
```

#### Reference response

Problems include:

- `model.train()` enables training behavior during evaluation.
- Inputs are not moved to the model's device.
- Autograd remains enabled, and storing losses retains computation graphs.
- `torch.tensor(losses)` attempts to construct a new tensor from tensors and can cause device or conversion errors.
- Each batch is weighted equally even when batch sizes differ.
- The loss object is recreated every iteration.
- Empty loaders are not handled.
- The model's prior mode is not restored.

A corrected version is:

```python
@torch.inference_mode()
def evaluate(model, loader, device):
    loss_fn = torch.nn.CrossEntropyLoss()
    previous_mode = model.training
    model.eval()
    total_loss = 0.0
    total_examples = 0

    try:
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            batch_size = y.shape[0]
            total_loss += loss.item() * batch_size
            total_examples += batch_size
    finally:
        model.train(previous_mode)

    if total_examples == 0:
        raise ValueError("Cannot evaluate an empty loader")
    return total_loss / total_examples
```

The remaining PyTorch, training, debugging, LLM, generative-AI, and agent questions are maintained as tagged, questions-only entries in the [AI Coding full question bank](./ai-coding.md#2-full-question-bank).
