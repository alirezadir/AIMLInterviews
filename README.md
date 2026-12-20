<p align="center">
<img width="720" src="src/imgs/cover.png">
</p>

English | [简体中文](README-CN.md) | [فارسی](README-FA.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![Code style: black](https://img.shields.io/badge/code%20style-black-000.svg)](https://github.com/psf/black) [![GitHub stars](https://img.shields.io/github/stars/alirezadir/AIMLInterviews?style=social)](https://github.com/alirezadir/AIMLInterviews/stargazers) [![GitHub forks](https://img.shields.io/github/forks/alirezadir/AIMLInterviews?style=social)](https://github.com/alirezadir/AIMLInterviews/network) [![Last Commit](https://img.shields.io/github/last-commit/alirezadir/AIMLInterviews)](https://github.com/alirezadir/AIMLInterviews/commits/main) [![GitHub issues](https://img.shields.io/github/issues/alirezadir/AIMLInterviews)](https://github.com/alirezadir/AIMLInterviews/issues) [![Contributors](https://img.shields.io/github/contributors/alirezadir/AIMLInterviews)](https://github.com/alirezadir/AIMLInterviews/graphs/contributors) [![Tweet](https://img.shields.io/twitter/url?label=Share%20on%20X&url=https%3A%2F%2Fgithub.com%2Falirezadir%2FAIMLInterviews&style=social)](https://twitter.com/intent/tweet?text=Check%20out%20AIMLInterviews%20by%20%40alirezadira%20%E2%80%94%20A%20guide%20to%20prepare%20for%20AI%2FML%20interviews!&url=https%3A%2F%2Fgithub.com%2Falirezadir%2FAIMLInterviews&hashtags=MachineLearning,MLinterviews,AI)

## News

:newspaper: This repository is now **AIMLInterviews**. It has been reorganized around AI engineering roles: LLM and agent coding comes first, GenAI fundamentals come with deep-dive topic pages, and system design is AI-first. Classic ML content now lives in a separate track.

### AIMLInterviews 1:1 Coaching & Mock Interviews

I now offer **1:1 AI/ML interview coaching & mock interviews** for AI/ML Engineers, Applied AI Scientists, Research Engineers, Research Scientists, AI Strategists, Engineering Managers, and senior AI leaders.

Topics include technical interviews (AI/ML system design, GenAI & Agentic AI fundamentals, ML fundamentals, AI coding, and more), behavioral interviews, and leadership interviews.

Learn more: [https://aimlinterviews.io](https://aimlinterviews.io)

---

# AI / Machine Learning Interviews :robot:

This repo is a guide to preparing for **AI engineering and ML technical interviews** at big tech companies, frontier AI labs, and AI startups. It focuses on modern AI: LLMs, generative AI, and agentic systems. Classic ML is kept as a separate, shorter track for roles that still emphasize it.

The guide is based on the author's own interview preparation and experience. In 2020 he received five simultaneous offers from Meta (ML Specialist), Google (ML Engineer), Amazon (Applied Scientist), Apple (Applied Scientist), and Roku (ML Engineer). In 2025 he received repeat offers from Amazon and Apple (AI Tech Lead).

> **Remember:** Interviewing is a skill, and the more skillful you are, the better the results will be.

## Interview modules

Most AI engineering loops combine the modules below. Work through them in order, and skip the ones your target roles do not use.

| # | Module | What it covers |
| --- | --- | --- |
| 1 | [AI Coding](src/MLC/ai-coding.md) | Implement LLM, GenAI, and agentic building blocks in Python and PyTorch: attention, RoPE, KV cache, sampling, LoRA, DPO, PPO/GRPO, and agent loops. Includes tested answers and a TorchLeet-aligned question bank. |
| 2 | [GenAI, LLM, and Agentic AI Fundamentals](src/genai/llm-fundamentals.md) | Breadth knowledge: transformers, post-training, inference, RAG, agents, evaluation, and multimodal models, with [deep-dive topic pages](src/genai/llm-fundamentals.md#deep-dive-topic-pages) on SFT, LoRA, DPO, GRPO, KV cache, speculative decoding, and more. |
| 3 | [AI System Design](src/MLSD/ml-system-design.md) | A 12-step framework for designing RAG systems, agents, LLM platforms, and multimodal products, plus practice prompts and a [template](src/MLSD/mlsd-template.md). |
| 4 | [ML Depth (Project Deep Dive)](src/ml-depth.md) | How to defend your own projects as the interviewer probes deeper, one decision at a time. |
| 5 | [Behavioral and Leadership](src/behavioral/behavior.md) | STAR stories, leadership signals, and common questions. |
| 6 | [DSA Coding](src/lc-coding.md) | LeetCode-style algorithms and data structures. |

### Classic ML track

Use these when a role still emphasizes recommendation, ranking, ads, search, or general ML breadth.

| Module | What it covers |
| --- | --- |
| [Classic ML Fundamentals](src/ml-fundamental.md) | Supervised and unsupervised learning, evaluation, deep learning basics, and statistics. |
| [Classic ML System Design](src/MLSD/classic-ml-system-design.md) | Case studies for recommendation, feed ranking, ads, search, and perception. |
| [Classic ML coding questions](src/MLC/ai-coding.md#classic-ml--less-frequent) | Regression, trees, k-means, metrics, and preprocessing implementations. |

### Resources

- [GenAI Learning Resources](src/genai-resources.md): courses and repositories for LLMs, RAG, and agents.
- [Agentic AI Systems](https://github.com/alirezadir/Agentic-AI-Systems): a companion repo on agent design, implementation, and interview prep.
- [AIMLInterviews MCP Server](MCP/README.md): an AI tutor that works over this curriculum.

## AI Tutor with MCP

Turn any MCP-compatible AI assistant into an AI/ML interview coach with `aimlinterviews-mcp`. It finds curriculum problems, offers progressive hints, builds learning and company preparation plans, and reviews answers in a no-spoilers teaching style.

```bash
claude mcp add aimlinterviews -- npx -y aimlinterviews-mcp
# or
codex mcp add aimlinterviews -- npx -y aimlinterviews-mcp
```

Clone this repository first, then run the command from the clone or set `AIMLINTERVIEWS_ROOT`. See the [MCP server guide](MCP/README.md) for configuration, tools, and development instructions.

## Notes

- Interview loops differ across companies, but the modules above are similar across big tech companies. Startups and AI labs often tailor rounds to their own products, and many now add an AI coding or agent-building round.
- The guide focuses on AI/ML engineering, applied science, and tech lead roles. Research scientist and data science loops differ, but several modules still apply.

## Contribution

Feedback and contributions are very welcome :blush:. To contribute, open a pull request with your suggested changes.

Before you open a pull request, run the same checks as CI:

```bash
pip install -r requirements.txt
python -m unittest discover -s src/MLC/tests -p "test_*.py"   # AI Coding answers
python -m unittest discover -s tests -p "test_*.py"           # translation tooling
cd MCP && npm ci && npm test                                  # MCP tutor
```
