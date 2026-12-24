# Agents and Tool Use

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> An agent is an LLM running in a loop that chooses actions, usually tool calls, until a task is done. Interviews test whether you can build that loop so it is safe, bounded, observable, and cheaper than the alternatives.

## What it is
**Tool calling** lets a model ask the host program to run a function. The host describes each tool with a name, a description, and a JSON schema for its arguments. The model replies with a structured call, the host validates and executes it, and the result goes back into the context as a new message.

An **agent** repeats this: read state, pick an action, observe, repeat, until the model gives a final answer or a limit is hit. The key design rule is that **the model proposes and code decides**. Deterministic code owns permissions, budgets, retries, and termination.

Not every LLM feature needs an agent. A **workflow** with fixed steps (prompt chaining, routing, parallel fan-out, evaluator–optimizer loops) is cheaper, faster, and easier to test. Use an open-ended agent only when the steps cannot be known in advance.

## The algorithm
**A bounded agent loop:**
1. Build the context: system instructions, tool definitions, the task, and the trimmed history.
2. Call the model. If it returns a final answer, stop.
3. For each tool call: check that the tool exists and the caller is allowed to use it, validate arguments against the schema, and ask for human approval if the call has side effects that need it.
4. Execute with a timeout. Retry transient failures with backoff, using an idempotency key so a retry cannot repeat a side effect.
5. Append the result (or a typed error the model can recover from) to the history.
6. Check budgets: steps, tokens, cost, wall-clock time, and repeated identical calls. On breach, stop with a typed reason such as `max_steps` or `loop_detected`.
7. Log every step: the model's proposal, the approval decision, the call, the result, and timing.

**Common patterns:**
- **ReAct:** interleave short reasoning with actions and observations.
- **Plan then execute:** write a plan first, then run steps, re-planning on failure.
- **Reflection:** have the model (or a separate judge) critique a draft and revise it.
- **Orchestrator and subagents:** a lead agent delegates focused subtasks to subagents with their own context windows, then merges their results.

**Protocols.** The Model Context Protocol (MCP) standardizes how applications expose tools, resources, and prompts to models, so one tool server can serve many clients.

## What you should be able to write
- Tool-argument validation against a JSON schema ([answer](../../MLC/problems/agentic_ai/tool_argument_validation.py), AIC-AGT-001).
- A tool registry with permission checks ([answer](../../MLC/problems/agentic_ai/tool_registry.py), AIC-AGT-002).
- A bounded loop that returns a final answer or a typed stop reason ([answer](../../MLC/problems/agentic_ai/bounded_agent_loop.py), AIC-AGT-006).
- Retries that do not duplicate side effects ([answer](../../MLC/problems/agentic_ai/retry_with_idempotency.py), AIC-AGT-004).
- Token-budgeted memory that keeps pinned instructions and recent turns ([answer](../../MLC/problems/agentic_ai/sliding_window_memory.py), AIC-AGT-005).
- Loop detection and a test harness with a scripted fake model (AIC-AGT-008, AIC-AGT-010).

## Key trade-offs and focus points
- **Tool design matters more than prompting.** Few, well-named tools with clear descriptions, small argument sets, and informative errors beat many overlapping tools. Return concise results; large outputs flood the context.
- **Context management.** Long trajectories exceed the window. Summarize old steps, store large tool outputs outside the context and pass references, and keep the system prompt and tool definitions stable to benefit from prefix caching.
- **Reliability compounds.** If each step succeeds 95% of the time, a 20-step task succeeds about 36% of the time. Shorter trajectories, verification steps, and checkpoints matter.
- **Multi-agent cost.** Subagents parallelize broad work and isolate context, but multiply token usage and add coordination failures. Use them for breadth-heavy tasks such as research, not for tightly coupled edits.
- **Safety.** Treat every tool result as untrusted input that may contain prompt injection. Gate irreversible actions behind approval, use least-privilege credentials, and sandbox code execution. See [prompt injection and guardrails](prompt-injection.md).
- **Evaluation.** Score whole trajectories: task success, steps and cost per success, tool-selection accuracy, and safety violations. Replay recorded traces against new model versions. See [LLM evaluation](llm-evaluation.md).

## Questions to ask the interviewer
- Which actions have side effects, and which are reversible?
- Is a human available to approve risky steps, and with what latency?
- What are the budget limits per task: time, tokens, money?
- How is success checked? Is there a verifier, tests, or only human review?
- What tools exist already, and who owns their permissions?

## Common interview questions
- When would you use a fixed workflow instead of an agent?
- Implement an agent loop with tool calling, a step limit, and loop detection.
- How do you stop an agent from looping, overspending, or taking unsafe actions?
- How do you evaluate a coding or customer-support agent before launch?
- What goes wrong when tool outputs are large, and how do you handle it?
- When does a multi-agent design beat a single agent?

## Further reading
- [Building effective agents (Anthropic)](https://www.anthropic.com/engineering/building-effective-agents)
- [ReAct: Synergizing Reasoning and Acting in Language Models (Yao et al., 2022)](https://arxiv.org/abs/2210.03629)
- [Toolformer (Schick et al., 2023)](https://arxiv.org/abs/2302.04761)
- [Reflexion (Shinn et al., 2023)](https://arxiv.org/abs/2303.11366)
- [Model Context Protocol](https://modelcontextprotocol.io)
- [SWE-bench (Jimenez et al., 2023)](https://arxiv.org/abs/2310.06770) and [τ-bench (Yao et al., 2024)](https://arxiv.org/abs/2406.12045), two common agent benchmarks
- [Agentic AI Systems repo](https://github.com/alirezadir/Agentic-AI-Systems) for agent system design depth
