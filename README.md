<p align="center">
  <img width="900" src="src/imgs/cover-rounded.png" alt="AI/ML Engineering Interviews">
</p>

English | [简体中文](README-CN.md) | [فارسی](README-FA.md)

[![1:1 coaching](https://img.shields.io/badge/1%3A1%20coaching-aimlinterviews.io-7c3aed)](https://aimlinterviews.io) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![GitHub stars](https://img.shields.io/github/stars/alirezadir/AIMLInterviews?style=social)](https://github.com/alirezadir/AIMLInterviews/stargazers) [![Last Commit](https://img.shields.io/github/last-commit/alirezadir/AIMLInterviews)](https://github.com/alirezadir/AIMLInterviews/commits/main) [![npm: aimlinterviews-mcp](https://img.shields.io/npm/v/aimlinterviews-mcp?label=MCP%20tutor)](https://www.npmjs.com/package/aimlinterviews-mcp)

## News

<p align="center">
  <a href="https://aimlinterviews.io"><img src="src/imgs/coaching-banner.svg" width="900" alt="AIMLInterviews 1:1 AI/ML interview coaching and mock interviews. Book a session at aimlinterviews.io"></a>
</p>

> [!TIP]
> ### AIMLInterviews 1:1 Coaching & Mock Interviews
>
> I now offer **1:1 AI/ML interview coaching & mock interviews** for AI/ML Engineers, Applied AI Scientists, Research Engineers, Research Scientists, AI Strategists, Engineering Managers, and senior AI leaders.
>
> Topics include technical interviews (AI/ML system design, GenAI & Agentic AI fundamentals, ML fundamentals, AI coding, and more), behavioral interviews, and leadership interviews.
>
> **Learn more and book a session: [aimlinterviews.io](https://aimlinterviews.io)**

:newspaper: This repository is now **AIMLInterviews**, updated for 2026 with expanded LLM, multimodal AI, post-training, and GenAI system-design content.

---

# AI / Machine Learning Interviews :robot:

A guide to preparing for **AI engineering and ML technical interviews** at big tech companies, frontier AI labs, and AI startups. The coding, fundamentals, and system design modules each have a **GenAI / Agentic AI** part and a **classic ML** part, so you can study the one your target roles use, or both.

> **Remember:** Interviewing is a skill, and the more skillful you are, the better the results will be.

## Interview modules

Most AI and ML loops combine the modules below. Work through them in order, and skip the ones your target roles do not use.

### 1. ML Coding

- **GenAI / Agentic AI:** [ML Coding question bank](src/MLC/ml-coding.md#question-bank). Implement LLM, GenAI, and agent building blocks in Python and PyTorch (attention, KV cache, sampling, LoRA, DPO, agent loops), with tested answers, a [PyTorch question bank](src/MLC/pytorch-ml-coding.md), and a timed [PyTorch mock interview](src/MLC/pytorch-ml-coding-mock.md).
- **Classic ML:** the [Classic ML category](src/MLC/ml-coding.md#classic-ml) of the same question bank. Regression, trees, k-means, metrics, and preprocessing, with [notebooks](src/MLC/notebooks/) for k-means, kNN, and linear and logistic regression.

### 2. ML Fundamentals (Breadth)

- **GenAI / Agentic AI:** [GenAI, LLM, and Agentic AI Fundamentals](src/genai/llm-fundamentals.md). Transformers, post-training, inference, RAG, agents, evaluation, and multimodal models, with [deep-dive topic pages](src/genai/llm-fundamentals.md#deep-dive-topic-pages).
- **Classic ML:** [Classic ML Fundamentals](src/ml-fundamental.md). Supervised and unsupervised learning, evaluation, deep learning basics, and statistics.

### 3. System Design

- **GenAI / Agentic AI:** [AI System Design](src/MLSD/ml-system-design.md). A 9-step formula for designing RAG systems, agents, LLM platforms, and multimodal products, with worked answers, a question bank, and a [template](src/MLSD/mlsd-template.md).
- **Classic ML:** [Classic ML System Design](src/MLSD/classic-ml-system-design.md). The 9-step ML system design formula, plus case studies for recommendation, feed ranking, ads, search, and perception.

### 4. ML Depth (Project Deep Dive)

[ML Depth](src/ml-depth.md): how to defend your own projects, GenAI or classic ML, as the interviewer probes deeper, one decision at a time.

### 5. Behavioral and Leadership

[Behavioral and Leadership](src/behavioral/behavior.md): STAR stories, leadership signals, and common questions.

### 6. DSA Coding

[DSA Coding](src/lc-coding.md): LeetCode-style algorithms and data structures.

### Study plans

- **2 weeks (refresh):** ML Coding answered questions, GenAI sample questions, one AI system design mock, your ML Depth story, and 8 behavioral stories.
- **4 weeks:** add the LLM and agent coding tracks, all GenAI sections with their topic pages, the AI system design worked answers, and mixed DSA sets.
- **8 weeks (career switch):** start with DSA patterns and the LLM coding track; finish with the full question bank under time limits, 8+ system design mocks, and the classic ML subsections if your targets need them.

### Resources

- [GenAI Learning Resources](src/genai-resources.md): courses and repositories for LLMs, RAG, and agents.
- [Agentic AI Systems](https://github.com/alirezadir/Agentic-AI-Systems): a companion repo on agent design, implementation, and interview prep.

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

## Contribution

Feedback and contributions are very welcome :blush:. To contribute, open a pull request with your suggested changes.

<details>
<summary>Run the same checks as CI before opening a pull request</summary>

```bash
pip install -r requirements.txt
python -m unittest discover -s src/MLC/tests -p "test_*.py"   # ML Coding answers
python -m unittest discover -s tests -p "test_*.py"           # translation tooling
cd MCP && npm ci && npm test                                  # MCP tutor
```

</details>
