# Coding Agent (Works in a Repository and Opens Pull Requests)

[← Back to AI System Design](../ml-system-design.md#1-worked-answers)

> An engineer assigns a task ("fix this bug", "add this endpoint"); an agent explores the repository, edits code, runs tests in a sandbox, and opens a pull request for human review. **Core pattern:** isolated sandbox per task → agent loop with code tools → verification by tests and linters → human review as the release gate → trajectory evaluation on real tasks.

This is a worked answer to the practice prompt "Design a coding agent that works in a repository and submits changes". It follows the [AI System Design Formula](../ml-system-design.md#2-the-ai-system-design-formula). For the underlying technique, see the [agents and tool use deep dive](../../genai/topics/agents-tool-use.md).

## 1. Clarify the problem

- Where do tasks come from? Assume issues or chat requests from engineers in a company with many repositories.
- What does "done" mean? A pull request that passes CI and is approved by a human reviewer. The agent never merges or deploys.
- Which languages and build systems? Assume several, with existing CI per repository.
- Interactive or background? Assume background tasks that take minutes, with the option to steer through comments.
- What are the risks? Leaking secrets or code, damaging shared infrastructure, introducing subtle bugs or security holes, and wasting reviewer time.

## 2. Requirements and scale

| Requirement | Target |
| --- | --- |
| Users | 5,000 engineers, about 10K tasks/day |
| Task length | About 30 agent steps and 15 minutes on average |
| Concurrency | 10K × 15 min ÷ 480 working minutes ≈ 300 sandboxes on average, about 1,000 at peak |
| Tokens | 30 steps × about 40K context tokens ≈ 1.2M input tokens per task, mostly cached prefix |
| Latency | First visible progress within 1 minute; most tasks finish within 30 minutes |

**Cost driver.** Input tokens dominate because each step resends the growing context. Prefix caching, context trimming, and smaller models for simple steps are the main levers.

## 3. Success metrics

| Layer | Metric | Counter-metric |
| --- | --- | --- |
| Outcome | PRs merged with little or no human change | Reviewer time per PR, post-merge reverts and bugs |
| Agent quality | Task success on an offline suite, steps and cost per success | Abandoned or looping tasks |
| Safety | Secret exposure, out-of-scope file changes, disallowed network calls (target 0) | — |
| Experience | Time to first PR, share of tasks needing clarification | — |

## 4. Architecture

```text
Engineer (issue, chat, PR comment)
        │
        ▼
Task service: parse request, pick repo, check permissions, create task record
        │
        ▼
Sandbox manager: fresh container per task (repo checkout, toolchain, no prod credentials,
                 egress allow-list: package registries only)
        │
        ▼
Agent runtime (bounded loop) ── model gateway (large model for planning/editing,
        │                         smaller model for summarizing and search)
        │ tools: list/search files, read file, edit file (diff), run command (timeout),
        │        run tests, ask the user a question
        ▼
Verification: build, tests, linters, type checks, secret scan on the diff
        │
        ▼
Pull request with summary, test evidence, and trace link ──► human review ──► CI ──► merge by human
        │
        ▼
Traces, metrics, feedback (review comments, reverts) → evaluation sets
```

## 5. Key design choices

- **Sandbox first.** Each task gets an isolated container with the repository and its toolchain, no production credentials, a CPU and time limit, and an egress allow-list. The agent can run anything inside it because nothing inside it matters outside.
- **Tools.** Small, sharp tools: code search (lexical and symbol-aware), read file ranges, apply a diff, run a command with a timeout and truncated output. Return compact results (for example, the first failing test with its traceback, not 10,000 log lines).
- **Context management.** Start with a repository map (directory tree, key files, build and test commands from a project instructions file). Read files on demand. Summarize old steps and drop stale tool outputs as the context grows, keeping the task statement, plan, and current diff.
- **Plan, act, verify.** The agent writes a short plan, makes changes, and runs relevant tests. It does not report success until tests it ran pass; it must say which tests it ran and which it could not.
- **Budgets and stop reasons.** Step, token, and wall-clock limits; loop detection on repeated identical edits or commands. On a limit, stop and report what was done and what is blocking.
- **Human in the loop.** Ask clarifying questions when the task is ambiguous. Human review is the release gate, so optimize the PR for review: small diffs, clear summary, evidence.
- **Model choice.** A strong model for planning and edits; a cheaper model for summarizing logs and searching. Parallel attempts (best of N, picked by tests) raise success on hard tasks at a multiple of the cost.

## 6. Evaluation

- **Offline suite.** Real past tasks from the company's repositories: the issue text, the repository state before the fix, and hidden tests from the human fix. Success means the hidden tests pass and existing tests still pass. Public benchmarks such as SWE-bench are useful for model selection but do not replace an internal suite.
- **Beyond tests.** A judge model and sampled human review score code quality, scope discipline (no unrelated changes), and PR description accuracy.
- **Trajectory metrics.** Steps, cost, tool errors, and time per task; how often the agent claimed success incorrectly.
- **Online.** Merge rate, review rounds, time to merge, and revert rate compared with human-authored PRs of similar size.

## 7. Safety and security

- **Prompt injection.** Issue text, code comments, dependency source, and web pages can contain instructions. The sandbox has no credentials worth stealing and limited egress, so a successful injection has limited impact. See [prompt injection](../../genai/topics/prompt-injection.md).
- **Secrets.** Scan diffs and logs for secrets before they leave the sandbox. Never mount production credentials.
- **Scope.** Restrict which paths the agent may modify per repository (for example, no CI configuration or ownership files without explicit approval).
- **Supply chain.** New dependencies are flagged for reviewer attention.
- **Audit.** Store the full trace (model calls, commands, diffs) for each PR.

## 8. Observability and improvement

Dashboards by repository and task type show success, cost, and failure reasons (build broken, tests missing, ambiguous task). Review comments and reverts become new evaluation tasks. Repositories with low success often need better project instructions or faster tests, which is often a cheaper fix than a better model.

## Follow-up questions

- How would you let the agent handle a monorepo with a 2-hour full test suite?
- The agent fixes the failing test by changing the test. How do you detect and prevent that?
- How would you support many tasks on the same repository without conflicting PRs?
- When is running several attempts in parallel worth the cost?
- How would you measure whether the agent actually saves engineering time?
