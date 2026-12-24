import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";

export function createFixtureRepository(): string {
  const root = mkdtempSync(join(tmpdir(), "aimlinterviews-mcp-"));
  const files: Record<string, string> = {
    "README.md": "# AIMLInterviews\n",
    "src/lc-coding.md": [
      "# General coding",
      "## Common Questions",
      "- How would you find two values that sum to a target?",
    ].join("\n"),
    "src/MLC/ml-coding.md": [
      "# AI coding",
      "## 1. AI coding questions with answers",
      "### LLMs",
      "| ID | Problem | Difficulty | Tags | Evidence | Answer |",
      "| --- | --- | --- | --- | --- | --- |",
      "| AIC-LLM-001 | Stable softmax | ![Easy](./assets/difficulty-easy.svg) | `numerical-stability`, `vectorization` | TL | [Python](./problems/language_models/softmax.py) |",
      "| AIC-LLM-002 | Append-only KV cache | ![Medium](./assets/difficulty-medium.svg) | `llm-inference`, `attention` | TL | [PyTorch](./problems/language_models/kv_cache.py) |",
      "## 2. Full question bank",
      "### LLMs and inference",
      "| ID | Question | Difficulty | Tags | Evidence |",
      "| --- | --- | --- | --- | --- |",
      "| AIC-LLM-001 | Implement a numerically stable softmax over the last axis. | Easy | `numerical-stability` | DML |",
      "| AIC-LLM-003 | Implement beam search with length normalization. | Hard | `llm-decoding` | TL |",
      "## Interview method",
      "Explain shapes, tests, and complexity.",
    ].join("\n"),
    "src/MLC/pytorch-ml-coding.md": [
      "# PyTorch coding",
      "## Batched linear layer - 20 minutes",
      "#### Question",
      "Implement a batched linear layer and explain tensor shapes.",
      "#### Reference response",
      "SECRET_REFERENCE_IMPLEMENTATION",
      "## Common tensor questions",
      "1. **How do you stop gradients through a tensor?**",
      "Answer: SECRET_INLINE_ANSWER",
    ].join("\n"),
    "src/ml-fundamental.md": [
      "# ML fundamentals",
      "## Sample Questions",
      "- Explain the bias-variance tradeoff?",
      "## Evaluation",
      "Choose metrics that match the business objective.",
    ].join("\n"),
    "src/MLSD/ml-system-design.md": [
      "# ML system design",
      "## System Design Sample Questions",
      "- Design a Meta newsfeed ranking system?",
      "- Design a Google search autocomplete system?",
    ].join("\n"),
    "src/genai/llm-fundamentals.md": [
      "# GenAI, LLM, and Agentic AI Fundamentals",
      "## 8. Sample questions",
      "- Compare MHA, MQA, and GQA. Why do most open models use GQA?",
    ].join("\n"),
    "src/genai/topics/kv-cache.md": [
      "# KV Cache and PagedAttention",
      "## What it is",
      "The KV cache stores past keys and values for decoding.",
      "## Common interview questions",
      "- Why is prefill compute-bound and decode memory-bound?",
    ].join("\n"),
    "src/behavioral/behavior.md": [
      "# Behavioral",
      "## Common Questions",
      "- Tell me about a difficult technical decision?",
    ].join("\n"),
  };

  for (const [relativePath, content] of Object.entries(files)) {
    const fullPath = join(root, relativePath);
    mkdirSync(join(fullPath, ".."), { recursive: true });
    writeFileSync(fullPath, content, "utf8");
  }
  return root;
}
