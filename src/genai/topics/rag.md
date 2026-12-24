# Retrieval-Augmented Generation (RAG)

[← Back to GenAI fundamentals](../llm-fundamentals.md#deep-dive-topic-pages)

> RAG grounds a model's answer in documents fetched at request time. It is the default way to give an LLM fresh, private, or citable knowledge, and the most common GenAI system design prompt.

## What it is
A RAG system has two halves. **Indexing** (offline) splits documents into chunks, embeds them, and stores them in a search index. **Answering** (online) turns the user's question into one or more queries, retrieves candidate chunks, reranks them, and passes the best ones to the LLM with instructions to answer only from that context and to cite it.

Most quality problems are retrieval problems. If the right chunk is not in the context, the model either refuses or guesses. So treat retrieval quality as its own system with its own metrics, separate from generation quality.

## The algorithm
**Indexing:**
1. **Parse.** Extract text, tables, and structure from PDFs, HTML, and slides. Keep titles, section headings, and source metadata (URL, owner, permissions, timestamp).
2. **Chunk.** Split into passages of a few hundred tokens with some overlap, preferably on structural boundaries (headings, paragraphs) rather than fixed character counts. Prepend the document title or a short generated summary to each chunk so it stands on its own ("contextual" chunks).
3. **Embed and index.** Store a dense embedding per chunk in an ANN index (HNSW, IVF-PQ), plus a lexical index (BM25) over the same text.

**Answering:**
1. **Query understanding.** Rewrite follow-up questions into standalone queries using chat history. Optionally expand into several sub-queries, or generate a hypothetical answer and embed that (HyDE).
2. **Hybrid retrieval.** Run dense and BM25 search, then merge the ranked lists, for example with reciprocal rank fusion: $\text{score}(d) = \sum_{r} \frac{1}{k + \text{rank}_r(d)}$ with $k \approx 60$.
3. **Filter.** Apply metadata and access-control filters *before* anything reaches the model.
4. **Rerank.** Score the top 50 to 200 candidates with a cross-encoder that reads query and chunk together, and keep the top 5 to 20.
5. **Generate.** Put the instructions first, then the ranked chunks with IDs, then the question. Ask for citations by chunk ID, and for "I don't know" when the context does not contain the answer.
6. **Post-check.** Verify that each citation exists and, for high-stakes domains, that cited chunks support the claims.

## What you should be able to write
- Exact cosine top-k retrieval over a small corpus ([answer](../../MLC/problems/genai/rag_retrieval.py), AIC-GEN-003).
- TF-IDF or BM25 scoring ([TF-IDF answer](../../MLC/problems/language_models/tfidf.py), AIC-LLM-001).
- Reciprocal rank fusion of two ranked lists.
- A chunker that splits on headings and enforces a token limit with overlap.
- An in-batch contrastive loss for training a retriever ([answer](../../MLC/problems/genai/contrastive_loss.py), AIC-GEN-002).

## Key trade-offs and focus points
- **Chunk size.** Small chunks retrieve precisely but lose context. Large chunks keep context but dilute the embedding and waste tokens. Parent–child retrieval (match small chunks, return their parent section) gets some of both.
- **Dense versus lexical.** Dense search handles paraphrase. BM25 handles exact names, codes, and rare terms. Hybrid search is the safe default.
- **Bi-encoder versus cross-encoder.** Bi-encoders precompute document vectors and scale to millions of documents. Cross-encoders are far more accurate but must run per query–document pair, so use them only to rerank a short list. Late-interaction models (ColBERT) sit in between.
- **RAG versus long context versus fine-tuning.** Long context is simpler but costs more per request and degrades when the relevant passage is buried in the middle. Fine-tuning changes behavior and format, not reliable facts. Many systems combine RAG with a lightly tuned model.
- **Freshness and deletes.** Plan incremental re-indexing, tombstones for deleted documents, and re-embedding when the embedding model changes.
- **Permissions.** Filter by the caller's access rights at retrieval time. Never rely on the prompt to hide documents.
- **Agentic RAG.** Letting the model decide when and what to search (as a tool) helps multi-hop questions but adds latency and cost. Cap the number of searches.

## Evaluation
Measure retrieval and generation separately:
- **Retrieval:** recall@k and nDCG@k against labeled question–passage pairs. If recall@k is low, no prompt will fix the answer.
- **Generation:** faithfulness (claims supported by the context), answer relevance, and citation correctness, scored by humans or a calibrated LLM judge.
- **End to end:** task success and "correct refusal" rate on questions the corpus cannot answer.

See [LLM evaluation](llm-evaluation.md) and [metrics for AI system design](../../MLSD/mlsd-metrics.md).

## Questions to ask the interviewer
- How many documents, how often do they change, and in what formats?
- Do users have different access rights to documents?
- What are the latency budget and the cost per query target?
- How bad is a wrong answer compared with a refusal? Are citations required?
- Is there labeled data, or click and feedback logs, to evaluate and tune retrieval?

## Common interview questions
- Design a RAG assistant over a company's internal documents.
- Your RAG system gives confident wrong answers. How do you find out whether retrieval or generation is at fault?
- How do you choose chunk size and overlap?
- Why combine BM25 with dense retrieval? How do you merge their scores?
- When would you use long context or fine-tuning instead of RAG?
- How do you keep the index fresh and enforce document permissions?

## Further reading
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)
- [Dense Passage Retrieval (Karpukhin et al., 2020)](https://arxiv.org/abs/2004.04906)
- [ColBERT: late interaction over BERT (Khattab and Zaharia, 2020)](https://arxiv.org/abs/2004.12832)
- [Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE, Gao et al., 2022)](https://arxiv.org/abs/2212.10496)
- [Lost in the Middle: How Language Models Use Long Contexts (Liu et al., 2023)](https://arxiv.org/abs/2307.03172)
- [Introducing Contextual Retrieval (Anthropic)](https://www.anthropic.com/news/contextual-retrieval)
- [RAGAS: Automated Evaluation of Retrieval Augmented Generation (Es et al., 2023)](https://arxiv.org/abs/2309.15217)
