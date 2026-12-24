import assert from "node:assert/strict";
import { dirname } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { extractProblems } from "../src/catalog.js";
import { findRepositoryRoot, readRepositoryFile } from "../src/repository.js";

const SOURCE_PATH = "src/MLC/ml-coding.md";
const ANSWERED_HEADER = `| ID | Problem | Difficulty | Tags | Evidence | Answer |
| --- | --- | --- | --- | --- | --- |`;
const BANK_HEADER = `| ID | Question | Difficulty | Tags | Evidence |
| --- | --- | --- | --- | --- |`;

const MARKDOWN = [
  "## 1. AI coding questions with answers",
  "",
  "### LLMs",
  "",
  ANSWERED_HEADER,
  "| AIC-LLM-001 | TF-IDF | ![Medium](./assets/difficulty-medium.svg) | `nlp`, `retrieval` | [DML #60](https://www.deep-ml.com/problems/60) | [Python](./problems/language_models/tfidf.py) |",
  "| AIC-LLM-009 | Multi-head attention | ![Hard](./assets/difficulty-hard.svg) | `attention`, `modern-architectures` | TL, IR-Attention | [PyTorch](./problems/language_models/multi_head_attention.py) |",
  "",
  "### Classic ML — less frequent",
  "",
  ANSWERED_HEADER,
  "| AIC-ML-004 | k-nearest neighbors | ![Medium](./assets/difficulty-medium.svg) | `classical-ml`, `distance` | TL | [Python](./problems/classic_ml/knn.py) · [Notebook](./notebooks/k_nearest_neighbors.ipynb) |",
  "",
  "## 2. Full question bank",
  "",
  "### LLMs and inference",
  "",
  BANK_HEADER,
  "| AIC-LLM-001 | Implement TF-IDF for a query and corpus. | Medium | `nlp`, `retrieval` | DML |",
  "| AIC-LLM-021 | Implement beam search with length normalization. | Hard | `llm-decoding` | TL |",
  "",
  "### Agentic AI",
  "",
  BANK_HEADER,
  "| AIC-AGT-001 | Implement a bounded tool-calling loop. | Medium | `agentic-ai`, `tool-use` | IR-Agent |",
].join("\n");

test("AI coding tables produce stable AIC IDs with answered rows winning", () => {
  const first = extractProblems(SOURCE_PATH, MARKDOWN, "commit-a");
  const second = extractProblems(SOURCE_PATH, `# Preface\n\n${MARKDOWN}`, "commit-b");
  const byId = new Map(first.map((problem) => [problem.id, problem]));

  assert.deepEqual(
    [...byId.keys()].sort(),
    [
      "aiml:problem:ml-coding:aic-agt-001",
      "aiml:problem:ml-coding:aic-llm-001",
      "aiml:problem:ml-coding:aic-llm-009",
      "aiml:problem:ml-coding:aic-llm-021",
      "aiml:problem:ml-coding:aic-ml-004",
    ],
  );
  assert.equal(first.length, byId.size, "IDs shared by both sections are deduplicated");
  assert.deepEqual(
    first.map((problem) => problem.id).sort(),
    second.map((problem) => problem.id).sort(),
    "IDs do not depend on line positions",
  );

  const tfidf = byId.get("aiml:problem:ml-coding:aic-llm-001")!;
  assert.equal(tfidf.title, "TF-IDF");
  assert.equal(tfidf.sourceHeading, "LLMs");
  assert.equal(tfidf.difficulty, "medium");
  assert.ok(tfidf.tags.includes("nlp"));
  assert.ok(tfidf.tags.includes("retrieval"));
  assert.match(tfidf.prompt, /Implement TF-IDF for a query and corpus\./);
  assert.equal(tfidf.prompt.includes(".py"), false);
  assert.deepEqual(tfidf.answerPaths, ["src/MLC/problems/language_models/tfidf.py"]);
  assert.deepEqual(tfidf.companies, []);

  const mha = byId.get("aiml:problem:ml-coding:aic-llm-009")!;
  assert.equal(mha.difficulty, "hard");
  assert.deepEqual(mha.answerPaths, ["src/MLC/problems/language_models/multi_head_attention.py"]);

  const knn = byId.get("aiml:problem:ml-coding:aic-ml-004")!;
  assert.deepEqual(knn.answerPaths, [
    "src/MLC/problems/classic_ml/knn.py",
    "src/MLC/notebooks/k_nearest_neighbors.ipynb",
  ]);

  const beam = byId.get("aiml:problem:ml-coding:aic-llm-021")!;
  assert.equal(beam.title, "Implement beam search with length normalization.");
  assert.equal(beam.difficulty, "hard");
  assert.equal(beam.answerPaths, undefined);
  assert.equal(byId.get("aiml:problem:ml-coding:aic-agt-001")!.sourceHeading, "Agentic AI");
});

test("legacy priority ML coding tables remain supported", () => {
  const legacy = extractProblems(
    "src/MLC/ml-coding.md",
    [
      "## Priority ML coding problems",
      "| Problem | Difficulty | Tags | Company tags | Answer | Interview focus |",
      "| --- | --- | --- | --- | --- | --- |",
      "| k-nearest neighbors | ![Medium](../assets/difficulty-medium.svg) | distance, ranking | Uber, Meta | [Python](answer.py) | Top-k selection |",
    ].join("\n"),
    "commit-a",
  );
  assert.equal(legacy.length, 1);
  assert.equal(legacy[0].difficulty, "medium");
  assert.deepEqual(legacy[0].companies, ["Meta", "Uber"]);
});

test("real ml-coding.md catalogs every AIC ID exactly once", (context) => {
  const root = findRepositoryRoot(dirname(fileURLToPath(import.meta.url)));
  if (!root) {
    context.skip("AIMLInterviews repository not found above the test directory");
    return;
  }
  const markdown = readRepositoryFile(root, SOURCE_PATH);
  const expectedIds = new Set(
    [...markdown.matchAll(/^\|\s*(AIC-[A-Z]+-\d+)\s*\|/gm)].map((match) => match[1].toLowerCase()),
  );
  // A row is answered when its last cell (Answer) links to a local file.
  const answeredIds = new Set<string>();
  for (const line of markdown.split(/\r?\n/)) {
    const match = /^\|\s*(AIC-[A-Z]+-\d+)\s*\|/.exec(line);
    const cells = line.trim().replace(/^\||\|$/g, "").split("|");
    if (match && /\]\((?!https?:)[^)]+\)/.test(cells.at(-1) ?? "")) answeredIds.add(match[1].toLowerCase());
  }
  assert.ok(answeredIds.size > 0, "some questions have answers");

  const problems = extractProblems(SOURCE_PATH, markdown, "commit-a")
    .filter((problem) => /^aiml:problem:ml-coding:aic-/.test(problem.id));
  const ids = problems.map((problem) => problem.id.replace("aiml:problem:ml-coding:", ""));

  assert.ok(expectedIds.size > 0);
  assert.equal(ids.length, new Set(ids).size, "no duplicate IDs");
  const attention = problems.find((problem) => problem.id.endsWith(":aic-llm-002"));
  assert.ok(attention?.companies.includes("Anthropic"), "Companies column is parsed");
  assert.deepEqual(new Set(ids), expectedIds);
  for (const problem of problems) {
    assert.ok(problem.difficulty, `${problem.id} has a difficulty`);
    assert.ok(problem.tags.length > 0, `${problem.id} has tags`);
    const id = problem.id.replace("aiml:problem:ml-coding:", "");
    if (answeredIds.has(id)) {
      assert.ok(problem.answerPaths?.length, `${problem.id} keeps its answer links`);
      assert.ok(problem.answerPaths!.every((path) => path.startsWith("src/MLC/")));
    } else {
      assert.equal(problem.answerPaths, undefined, `${problem.id} is questions-only`);
    }
  }
});
