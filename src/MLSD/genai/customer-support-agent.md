# Customer Support Agent (Bounded Actions and Human Handoff)

[← Back to AI System Design](../ml-system-design.md#1-worked-answers)

> A chat agent for an online retailer answers questions, looks up orders, takes a few low-risk actions such as refunds under a limit, and hands off to a human when it should. **Core pattern:** intent routing → workflow for known tasks, bounded agent for the rest → policy checks in code → approval and handoff → trajectory evaluation.

This is a worked answer to the practice prompt "Design a support agent that can answer, troubleshoot, take bounded actions, and hand off to a human". It follows the [AI System Design Formula](../ml-system-design.md#2-the-ai-system-design-formula). For the underlying technique, see the [agents and tool use deep dive](../../genai/topics/agents-tool-use.md).

## 1. Clarify the problem

- Which channels? Assume web chat and in-app chat, in English and Spanish.
- What can it do? Answer policy questions, check order status, change a delivery address before shipping, start a return, and refund up to $50 (autonomy level 2 for reversible or capped actions, level 1 above the cap).
- Who is the user? Signed-in customers. The agent acts only on that customer's own orders.
- What happens today? Human agents handle all chats. The goal is to resolve routine chats automatically without hurting satisfaction.
- What is the worst failure? A wrong refund, an action on someone else's account, or a customer stuck in a loop with no way to reach a human.

## 2. Requirements and scale

| Requirement | Target |
| --- | --- |
| Volume | 1M chats/month → about 33K/day, peak about 3 new chats/s |
| Turns | About 6 turns per chat, 2 to 3 LLM calls per turn |
| Latency | First token under 1.5 s at p95; tool calls under 2 s each |
| Handoff | Human available within 2 minutes during staffed hours |
| Cost | Well below the cost of a human-handled chat |

**Token budget.** 33K chats × 6 turns × 2.5 calls × about 4K tokens ≈ 2B tokens/day. Most calls are small routing or extraction calls, so a model mix (small model for routing, larger for hard turns) matters for cost.

## 3. Success metrics

| Layer | Metric | Counter-metric |
| --- | --- | --- |
| Outcome | Resolution rate without a human, confirmed by no repeat contact within 7 days | CSAT, complaint rate |
| Handoff | Correct handoff rate (escalated when it should be) | Containment pressure suppressing needed handoffs |
| Actions | Correct action rate, audited weekly | Wrong refunds per 10K chats, refund dollars |
| Agent quality | Valid tool-call rate, steps per resolved chat | Loops, abandoned chats |
| Safety | Actions on wrong account (target 0), policy violations | Over-refusal |
| System | p95 latency, availability | Cost per resolved chat |

## 4. Architecture

```text
Customer chat ──► Gateway (auth, rate limits, session)
                     │
                     ▼
            Router (small model + rules): intent, language, risk, "wants human?"
           ┌─────────┼───────────────────────────────┐
           ▼         ▼                               ▼
   FAQ / policy   Workflows for top intents      Bounded agent
   (RAG answer)   (order status, address change, (tools, step and cost limits)
                   return, refund)                   │
           └─────────┼───────────────────────────────┘
                     ▼
          Policy engine (code): ownership, limits, eligibility ──► approval queue / human handoff
                     │
                     ▼
          Tool layer: Orders API, Returns API, Payments API (idempotent, scoped tokens)
                     │
                     ▼
          Trace store, QA sampling, evaluation, analytics
```

## 5. Design choices

- **Workflows first.** The top 10 intents cover most volume and have known steps. Implement them as deterministic workflows where the LLM only extracts fields (order number, new address) and writes the reply. This is cheaper, faster, and easier to test than an agent.
- **Agent for the long tail.** Unclear or multi-issue chats go to a bounded agent with the same tools, a step limit (about 8), a cost limit, and loop detection.
- **Policy in code.** Every tool call passes through a policy engine that checks that the order belongs to the signed-in customer, the action is allowed in the current order state, and amounts are within limits. The model cannot override it. Refunds above $50 go to a human approval queue.
- **Tools.** Narrow, typed tools (`get_order(order_id)`, `create_return(order_id, items, reason)`, `issue_refund(order_id, amount, reason)`) with scoped credentials for the current customer. Writes carry an idempotency key per chat and action, so retries cannot double-refund.
- **Knowledge.** Policy answers come from a RAG index over help-center articles and internal policy docs, with citations shown to the customer as links.
- **Memory.** The conversation state lives in a session store: verified customer ID, open order, actions taken. Long chats are summarized, but action history is kept verbatim.
- **Handoff.** Hand off when the customer asks, sentiment drops sharply, the agent hits a limit, confidence is low, or the topic is sensitive (fraud, legal, safety). Pass a summary and the trace to the human so the customer does not repeat themselves.

## 6. Evaluation

- **Offline simulation.** Build several hundred scenarios from historical chats, each with a scripted customer (an LLM playing the customer with a goal and persona), a seeded backend state, and an expected end state. Score by **checking the backend state** (was the right refund issued, was nothing else changed), plus judge scores for tone and policy compliance.
- **Adversarial set.** Customers asking about others' orders, social engineering for bigger refunds, prompt injection in order notes or product reviews, and abusive users.
- **Regression gate.** Every prompt, model, or tool change runs the full simulation. Release only if resolution holds and wrong-action rate does not rise.
- **Online.** Roll out by intent and traffic percentage. A/B test against human handling on resolution, repeat contact, and CSAT. QA staff review a daily sample of transcripts, weighted toward actions and low ratings.

## 7. Serving, latency, and cost

- Stream replies; run the router on a small model in under 300 ms.
- Keep the system prompt and tool definitions stable and first to benefit from prefix caching.
- Call independent tools in parallel (order lookup and policy retrieval).
- Track cost per resolved chat by intent; move intents with high agent cost into workflows.

## 8. Safety and reliability

- **Account isolation.** Tools only accept the authenticated customer's scope; order IDs from the conversation are verified against it.
- **Prompt injection.** Order notes, product reviews, and emails are untrusted text and never grant permissions. See [prompt injection](../../genai/topics/prompt-injection.md).
- **Tool failures.** Timeouts return a typed error; the agent apologizes and retries once or hands off. Never claim an action succeeded without a confirmed tool result.
- **Kill switches** per action type, and a fallback that routes everything to humans.
- **Audit log** of every action with chat ID, policy decision, and approver.

## 9. Observability and improvement

Trace every turn: router decision, model calls, tool calls, policy decisions, latency, and cost. Dashboards by intent show resolution, handoff, and cost. Mine handoffs and repeat contacts for new workflows, help-article gaps, and new evaluation scenarios.

## Follow-up questions

- How do you stop the agent from optimizing containment by avoiding handoffs?
- A new refund policy launches tomorrow. How do you update and verify the agent safely?
- How would you add voice support? What changes for latency and interruption?
- How do you evaluate tone and empathy reliably across languages?
- How would you decide which intents to move from the agent to a workflow?
