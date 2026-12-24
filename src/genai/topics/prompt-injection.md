# Prompt Injection and Guardrails

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> An LLM cannot reliably tell instructions from data. Any text it reads, from a user, a web page, an email, or a tool result, can try to take control. For AI products, and especially for agents with tools, this is the top security question in design interviews.

## What it is
**Prompt injection** is input that makes the model follow an attacker's instructions instead of the developer's.
- **Direct injection (jailbreaking):** the user types the attack, for example "ignore your previous instructions".
- **Indirect injection:** the attack hides in content the model reads on the user's behalf: a web page, a document in a RAG index, an email, a code comment, or a tool response. The user may never see it.

Injection becomes dangerous when three things meet: the model has access to **private data**, it reads **untrusted content**, and it can **send data out or take actions** (send email, call an API, render a link or image URL). Remove any one of the three and most attacks lose their impact.

**Guardrails** are the checks around the model that reduce risk: input and output classifiers, policy filters, schema validation, permission checks, and human approval.

## The algorithm
**Defense in depth for an LLM feature:**
1. **Least privilege.** Give the model and its tools only the data and actions the current user and task need. Enforce access control in code, not in the prompt.
2. **Separate trust levels.** Mark untrusted content clearly in the context (for example, inside delimited blocks) and tell the model it is data. This helps but is not a security boundary on its own.
3. **Constrain outputs.** Require structured output, validate it against a schema, and allow only known tools, domains, and argument ranges.
4. **Gate side effects.** Require human confirmation for irreversible or outward-facing actions such as payments, deletions, and sending messages.
5. **Block exfiltration channels.** Do not render arbitrary links or images from model output, restrict outbound network access, and strip secrets from context.
6. **Classify.** Run input and output classifiers for jailbreaks, injection patterns, toxic content, and PII. Accept that they reduce risk rather than remove it.
7. **Isolate by design for high-risk agents.** Let a privileged planner see only the trusted user request and produce a plan, while a quarantined model processes untrusted content and can only return values, never new instructions. Data flow is then checked by code.
8. **Monitor and red-team.** Log prompts, tool calls, and blocked events; run automated and human red-teaming before launch and after every model change.

## What you should be able to write
- Tool-argument validation and a permissioned tool registry ([validation answer](../../MLC/problems/agentic_ai/tool_argument_validation.py), [registry answer](../../MLC/problems/agentic_ai/tool_registry.py)).
- An approval gate that pauses an agent loop before a side-effecting tool call and records the decision.
- An output filter that strips or rewrites URLs to an allow-list before rendering.

## Key trade-offs and focus points
- **No complete fix exists.** Model training and classifiers lower attack success rates, but an adaptive attacker can usually find a bypass. Design so that a successful injection has limited impact.
- **Utility versus safety.** Every approval prompt and blocked tool adds friction. Tier actions by risk and reversibility, and auto-approve only the safe tier.
- **False positives.** Aggressive classifiers block legitimate requests, especially in security, medical, and legal domains. Measure over-refusal as well as attack success.
- **RAG and memory poisoning.** An attacker who can write to your index or long-term memory can inject into every future request that retrieves it. Control who can write, and track provenance.
- **Other OWASP risks.** Sensitive information disclosure, insecure output handling (model output passed to a shell or SQL), excessive agency, and unbounded consumption (cost attacks).

## Questions to ask the interviewer
- What data and actions can the model reach, and on whose behalf?
- Which content sources are untrusted: users, web, email, uploaded files, third-party tools?
- What is the worst realistic outcome of a successful attack?
- Is a human in the loop for risky actions? What latency is acceptable for approval?

## Common interview questions
- What is indirect prompt injection? Give an example against an email assistant.
- How would you secure an agent that can browse the web and send email?
- Why is "tell the model to ignore instructions in documents" not enough?
- How do you evaluate a model's robustness to jailbreaks and injection?
- How would you stop a RAG chatbot from leaking documents a user should not see?

## Further reading
- [Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection (Greshake et al., 2023)](https://arxiv.org/abs/2302.12173)
- [OWASP Top 10 for LLM Applications](https://genai.owasp.org/llm-top-10/)
- [The Dual LLM pattern for building AI assistants that can resist prompt injection (Simon Willison)](https://simonwillison.net/2023/Apr/25/dual-llm-pattern/)
- *Defeating Prompt Injections by Design* (CaMeL, Debenedetti et al., Google DeepMind, 2025), a capability-based version of the dual-model pattern
- [AgentDojo: a benchmark for prompt injection attacks and defenses on LLM agents (Debenedetti et al., 2024)](https://arxiv.org/abs/2406.13352)
