<!-- translation-source: README.md@88f3cce45cd0353b2b0e65fe24b58b17ec8c4f36 -->
<p align="center">
<img width="720" src="src/imgs/cover.png">
</p>

[English](README.md) | 简体中文 | [فارسی](README-FA.md)

[![许可证：MIT](https://img.shields.io/badge/License-MIT-blue.svg)](cn/LICENSE) [![代码风格：black](https://img.shields.io/badge/code%20style-black-000.svg)](https://github.com/psf/black) [![GitHub stars](https://img.shields.io/github/stars/alirezadir/AIMLInterviews?style=social)](https://github.com/alirezadir/AIMLInterviews/stargazers) [![GitHub forks](https://img.shields.io/github/forks/alirezadir/AIMLInterviews?style=social)](https://github.com/alirezadir/AIMLInterviews/network) [![最后一次提交](https://img.shields.io/github/last-commit/alirezadir/AIMLInterviews)](https://github.com/alirezadir/AIMLInterviews/commits/main) [![GitHub issues](https://img.shields.io/github/issues/alirezadir/AIMLInterviews)](https://github.com/alirezadir/AIMLInterviews/issues) [![贡献者](https://img.shields.io/github/contributors/alirezadir/AIMLInterviews)](https://github.com/alirezadir/AIMLInterviews/graphs/contributors) [![转发](https://img.shields.io/twitter/url?label=Share%20on%20X&url=https%3A%2F%2Fgithub.com%2Falirezadir%2FAIMLInterviews&style=social)](https://twitter.com/intent/tweet?text=Check%20out%20AIMLInterviews%20by%20%40alirezadira%20%E2%80%94%20A%20guide%20to%20prepare%20for%20AI%2FML%20interviews!&url=https%3A%2F%2Fgithub.com%2Falirezadir%2FAIMLInterviews&hashtags=MachineLearning,MLinterviews,AI)

## 最新动态

:newspaper: 本仓库现已更名为 **AIMLInterviews**，并已更新至 2026 版，扩展了 LLM、多模态 AI、后训练以及 GenAI 系统设计相关内容。

### AIMLInterviews 1 对 1 辅导与模拟面试

我目前为 AI / 机器学习工程师、应用 AI 科学家、研究工程师、研究科学家、AI 战略师、工程经理以及资深 AI 领导者提供 **1 对 1 AI / 机器学习面试辅导与模拟面试**。

辅导主题包括技术面试（AI / 机器学习系统设计、GenAI 与智能体 AI 基础、机器学习基础、AI 编程等）、行为面试和领导力面试。

了解更多：[https://aimlinterviews.io](https://aimlinterviews.io)

---

# AI / 机器学习面试 :robot:

本仓库旨在为准备大型科技公司相关岗位（尤其是 FAANG）的 **AI 和机器学习技术面试**提供一份指南。内容汇总自作者的个人经历和面试准备笔记：他曾在 2020 年同时获得 Meta（ML Specialist）、Google（ML Engineer）、Amazon（Applied Scientist）、Apple（Applied Scientist）和 Roku（ML Engineer）的 5 份录用通知，并在 2025 年再次获得 Amazon 和 Apple 的录用通知（AI Tech Lead）。

> **请记住：** 面试本身也是一项技能。你的面试能力越强，结果通常就会越好。

以下模块是不同公司技术类机器学习岗位面试中最常见的组成部分。我们将逐一介绍，并分享相应的准备方法：

<center>

| 章节 | 内容 |
| --- | --- |
| 第 1 章 | [DSA 编程](cn/src/lc-coding.md)（LeetCode 风格） |
| 第 2 章 | [机器学习编程](cn/src/MLC/ml-coding.md) |
| 第 3 章 | [机器学习广度（经典机器学习、生成式 AI、智能体 AI）](cn/src/ml-fundamental.md) |
| 第 4 章 | [系统设计](cn/src/MLSD/ml-system-design.md)（经典机器学习、生成式 AI、智能体 AI） |
| 第 5 章 | [行为与领导力面试](cn/src/behavior.md) |
| 资源 | [GenAI 学习资源](cn/src/genai-resources.md) |
| 资源 | [智能体 AI 系统](https://github.com/alirezadir/Agentic-AI-Systems.git) |
| AI 导师 | [AIMLInterviews MCP 服务器](MCP/README.md) |

</center>

## 基于 MCP 的 AI 导师

通过 `aimlinterviews-mcp`，可将任何兼容 MCP 的 AI 助手变为 AI / 机器学习面试教练。它能够发现课程题目、提供渐进式提示、制定学习计划和公司面试准备计划，并以不剧透答案的教学方式点评作答。

```bash
claude mcp add aimlinterviews -- npx -y aimlinterviews-mcp
# or
codex mcp add aimlinterviews -- npx -y aimlinterviews-mcp
```

请先克隆本仓库，然后在克隆目录中运行该命令，或设置 `AIMLINTERVIEWS_ROOT`。有关配置、工具和开发说明，请参阅 [MCP 服务器指南](MCP/README.md)。

**说明：**
* 不同公司的 AI 和机器学习面试并没有统一的固定结构。不过，我发现 FAANG 各家的组成模块非常相似。初创公司的面试通常会更贴近其自身业务场景和当前问题，而大公司往往会采用更一致的面试结构。

* 这里的指南主要聚焦于大公司的 *AI / 机器学习工程、应用科学家、Tech Lead* 岗位。虽然像 “Data Science” 或 “Research scientist” 这类相关岗位的面试结构会有所不同，但这里介绍的一些模块仍然可能有帮助。


# 贡献
* 非常欢迎反馈与贡献 :blush:
**如果你愿意参与贡献**，请通过 pull request 提交你建议的修改。
