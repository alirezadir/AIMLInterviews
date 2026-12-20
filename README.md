<p align="center">
<img width="720" src="src/imgs/cover.png">
</p>

English | [简体中文](README-CN.md) | [فارسی](README-FA.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![GitHub stars](https://img.shields.io/github/stars/alirezadir/AIMLInterviews?style=social)](https://github.com/alirezadir/AIMLInterviews/stargazers) [![Last Commit](https://img.shields.io/github/last-commit/alirezadir/AIMLInterviews)](https://github.com/alirezadir/AIMLInterviews/commits/main) [![npm: aimlinterviews-mcp](https://img.shields.io/npm/v/aimlinterviews-mcp?label=MCP%20tutor)](https://www.npmjs.com/package/aimlinterviews-mcp)

# AI / Machine Learning Interviews :robot:

A guide to preparing for **AI engineering and ML technical interviews** at big tech companies, frontier AI labs, and AI startups. It focuses on modern AI: LLMs, generative AI, and agentic systems. Classic ML is a separate, shorter track for roles that still emphasize it.

> **Remember:** Interviewing is a skill, and the more skillful you are, the better the results will be.

**Which track am I?** Targeting LLM, GenAI, agent, or applied AI roles: use the main modules below. Targeting recommendation, ranking, ads, or search roles: add the [Classic ML track](#classic-ml-track).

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
| [Classic ML System Design](src/MLSD/classic-ml-system-design.md) | The 9-step ML system design formula, plus case studies for recommendation, feed ranking, ads, search, and perception. |
| [Classic ML coding questions](src/MLC/ai-coding.md#classic-ml--less-frequent) | Regression, trees, k-means, metrics, and preprocessing implementations. |

### Start here: study plans

Pick the plan that fits your timeline. Each week mixes coding with one breadth or design topic, so nothing goes cold.

| Plan | Weeks 1–2 | Weeks 3–4 | Weeks 5–8 |
| --- | --- | --- | --- |
| **2 weeks** (refresh) | AI Coding answered questions · GenAI sample questions · one AI system design mock · your ML Depth dossier and 8 behavioral stories | — | — |
| **4 weeks** | AI Coding: LLM and agent tracks · GenAI sections 1–4 with their topic pages | AI System Design framework plus 4 practice prompts · GenAI sections 5–8 · ML Depth · behavioral stories · DSA mixed sets | — |
| **8 weeks** (career switch) | DSA patterns · AI Coding: LLM track · GenAI sections 1–3 | AI Coding: GenAI and agent tracks · GenAI sections 4–8 · first system design mocks | Full question bank under time limits · 8+ system design mocks · ML Depth drills · behavioral mocks · Classic ML track if your targets need it |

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

## About the author

The guide is based on the author's own interview preparation and experience. In 2020 he received five simultaneous offers from Meta (ML Specialist), Google (ML Engineer), Amazon (Applied Scientist), Apple (Applied Scientist), and Roku (ML Engineer). In 2025 he received repeat offers from Amazon and Apple (AI Tech Lead).

**1:1 coaching and mock interviews.** I offer AI/ML interview coaching for AI/ML Engineers, Applied AI Scientists, Research Engineers, Research Scientists, AI Strategists, Engineering Managers, and senior AI leaders. Sessions cover AI/ML system design, GenAI and agentic AI fundamentals, ML fundamentals, AI coding, and behavioral and leadership interviews. Learn more at [aimlinterviews.io](https://aimlinterviews.io).

## Contribution

Feedback and contributions are very welcome :blush:. To contribute, open a pull request with your suggested changes.

Before you open a pull request, run the same checks as CI:

```bash
pip install -r requirements.txt
python -m unittest discover -s src/MLC/tests -p "test_*.py"   # AI Coding answers
python -m unittest discover -s tests -p "test_*.py"           # translation tooling
cd MCP && npm ci && npm test                                  # MCP tutor
```
