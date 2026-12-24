# Enterprise Knowledge Assistant (RAG with Permissions and Citations)

[← Back to AI System Design](../ml-system-design.md#1-worked-answers)

> Employees ask questions in natural language and get answers grounded in internal documents, with citations, and never from documents they are not allowed to see. **Core pattern:** permission-aware hybrid retrieval → reranking → grounded generation with citations → evaluation that separates retrieval from generation.

This is a worked answer to the practice prompt "Design an access-controlled enterprise knowledge assistant with citations". It follows the [AI System Design Formula](../ml-system-design.md#2-the-ai-system-design-formula). For the underlying technique, see the [RAG deep dive](../../genai/topics/rag.md).

## 1. Clarify the problem

- Who asks, and about what? Assume 50,000 employees asking about policies, engineering docs, product specs, and support runbooks.
- Which sources? Assume a wiki, a document drive, a ticket system, and code-repository READMEs, each with its own permission model.
- Answer only, or also take actions? Assume answer only (autonomy level 0). Actions are a follow-up.
- How bad is a wrong answer? A confident wrong HR or security answer is worse than "I couldn't find this". So abstention is acceptable, and citations are required.
- Are there residency or compliance rules? Assume documents stay in the company's cloud region and the LLM is either self-hosted or a provider with zero data retention.

## 2. Requirements and scale

| Requirement | Target |
| --- | --- |
| Users | 20K daily active, about 5 questions each → 100K questions/day, peak about 10 QPS |
| Corpus | 10M documents, about 50M chunks; 1% of documents change per day |
| Freshness | Edits searchable within 15 minutes; permission changes effective within 5 minutes |
| Latency | First token under 2 s at p95; full answer under 8 s |
| Security | Zero tolerance for returning content the user cannot access |
| Cost | Roughly 9K tokens per question (8K context + 500 output) → under 1B tokens/day |

**Index size.** 50M chunks × 1,024 dims × 2 bytes ≈ 100 GB of fp16 vectors. Product quantization or int8 brings that to 15 to 50 GB, which fits a small sharded ANN cluster.

## 3. Success metrics

| Layer | Metric | Counter-metric |
| --- | --- | --- |
| Outcome | Answer accepted (no rephrase, thumbs-up, or ticket avoided) | Escalations that should have happened |
| Retrieval | Recall@20 and nDCG@10 on a labeled question set | Index cost |
| Generation | Faithfulness and citation correctness | Over-refusal on answerable questions |
| Safety | Permission leaks per million answers (target 0) | — |
| System | p95 time to first token, availability | Cost per answered question |

## 4. Architecture

```text
Sources (wiki, drive, tickets, repos)
   │ connectors: change feeds + ACL sync
   ▼
Ingestion: parse → clean → chunk (+ title/section context) → embed
   │                                   │
   ▼                                   ▼
Lexical index (BM25)          Vector index (ANN)      ACL store (doc → allowed groups)
   └───────────────┬───────────────────┘                   │
                   ▼                                       │
Query path: auth → query rewrite → hybrid retrieve ◄── permission filter
           → rerank (cross-encoder) → context builder → LLM (grounded, cites chunk IDs)
           → citation check → stream answer + sources
                   │
                   ▼
           Logs, feedback, eval sets
```

## 5. Data, indexing, and permissions

- **Connectors** read change feeds or poll each source, and sync permissions separately and more often than content.
- **Chunking.** Split on headings and paragraphs into about 300 to 500 tokens with small overlap. Prefix each chunk with document title and section path. Keep tables intact as a unit.
- **Permissions.** Store allowed users and groups as metadata on every chunk. Expand the caller's group memberships at query time and apply them as a **filter inside the retrieval query**, not after it, so top-k is never filled with forbidden results. Permission changes update chunk metadata without re-embedding.
- **Deletes.** Tombstone deleted documents immediately in both indexes and the cache.
- **Re-embedding.** Version the embedding model. When it changes, build a new index in the background and switch over after evaluation.

## 6. Models

- **Query rewriting:** a small, fast LLM turns follow-ups into standalone queries and can split multi-part questions.
- **Retrieval:** BM25 plus a dense bi-encoder, merged with reciprocal rank fusion. Fine-tune the bi-encoder on click and citation logs once enough data exists.
- **Reranker:** a cross-encoder over the top 100, keeping 10 to 15 chunks.
- **Generator:** a strong instruction-following LLM prompted to answer only from the provided chunks, cite chunk IDs per sentence, and say it could not find the answer otherwise. Fine-tuning is not needed at launch.
- **Router:** send easy, high-confidence questions to a smaller model and hard ones to the larger model to control cost.

## 7. Evaluation

- **Golden set.** 500+ real questions labeled with the passages that answer them, sliced by source and department, plus unanswerable questions to test abstention.
- **Retrieval metrics** (recall@k, nDCG) gate any index, chunking, or embedding change.
- **Generation metrics** from a judge calibrated against human labels: faithfulness, citation correctness, completeness.
- **Permission tests.** Synthetic users with known access query for documents they cannot see. Any leak blocks release.
- **Online.** A/B test on answer acceptance and reformulation rate; review a weekly sample of low-rated answers.

## 8. Serving, latency, and cost

- Run retrieval and permission expansion in parallel; ANN search plus reranking takes about 150 to 300 ms.
- Stream tokens to hit the time-to-first-token target.
- Put the system prompt first so the provider or server can use prefix caching.
- Cache answers per (normalized question, permission set, index version) for frequent questions, invalidated when a cited document changes.

## 9. Safety and reliability

- Permission filtering is enforced in code at retrieval time; the LLM never sees unauthorized text.
- Treat document text as untrusted: a document can contain injected instructions. The assistant has no tools that send data out, and links are rendered only to known internal domains. See [prompt injection](../../genai/topics/prompt-injection.md).
- Redact secrets (keys, passwords) at ingestion.
- If the LLM is down, fall back to showing the top retrieved passages as search results.

## 10. Observability and improvement

Log the query, rewritten query, retrieved IDs, reranker scores, cited IDs, latency per stage, and feedback. Dashboards by source and department show where retrieval fails. Feed low-rated answers into labeling, then into the golden set and retriever fine-tuning.

## 11. Rollout

Start with one department and one or two sources, then expand. Use shadow mode to compare answers with existing search before launch. Gate each new source on its own retrieval and permission tests.

## Follow-up questions

- How would you let the assistant file a ticket or update a doc? What changes in the safety design?
- A user asks a question whose answer spans 30 documents. What breaks, and what would you do?
- How would you detect and handle documents that contradict each other or are out of date?
- How would you cut cost by half without losing quality?
- How do you prove to the security team that no permission leaks occur?
