# Search Ranking (E-commerce Product Search)

[← Back to Classic ML System Design](../classic-ml-system-design.md)

> Return the most relevant products for a text query on an e-commerce site. **Core pattern:** query understanding → lexical and embedding retrieval → multi-stage learning to rank → blending and filtering.

## 1. Clarify the problem

- General web search, or a specialized catalog such as products? Assume products.
- What is the business goal: clicks, successful sessions, or conversions?
- Is personalization required? Assume light personalization only.
- How many languages must be supported?
- Which item attributes exist (title, description, category, price, reviews, availability)?
- How do users search: free text, filters, sort options?
- Are there domain-specific issues, such as out-of-stock items or price changes?

## 2. Requirements and scale

| Requirement | Target |
| --- | --- |
| Use case | User types a query; the system returns a ranked results page |
| Scale | ~50M daily active users; ~5M queries per day used for training; 100M+ items |
| Latency | A few hundred milliseconds end to end |
| Constraints | Budget and hardware limits; privacy; legal rules on promoted items |

## 3. Frame it as an ML task

- **Objective:** rank items by relevance, where relevance is a weighted combination of click, successful session (long dwell or add to cart), and conversion.
- **Input → output:** a text query (plus user and context) → a ranked list of items.
- **Approach:** retrieval for recall, then learning to rank for precision. A multi-task ranker can predict click, success and conversion together.

## 4. Metrics

| Offline | Online |
| --- | --- |
| **nDCG@k** (chosen: supports graded relevance) | Query success rate: a click with dwell time > T, or add to cart |
| Precision@k, recall@k, MRR, mAP | Conversion rate and revenue per search |
| ROC-AUC for the first-stage classifier | Query reformulation and abandonment rates (lower is better) |
| | CTR (watch for clickbait: it does not measure relevance) |

## 5. Architecture

```
query → Query understanding → Candidate generation → Stage-1 ranker → Stage-2 ranker → Blender → Filter → results page
```

**Query understanding.** Spell correction, normalization, query expansion (add synonyms such as "trousers" for "pants") and relaxation (drop words such as "good"), plus intent and category classification.

**Candidate generation** (recall: from ~100M items to ~100K).
- **Lexical retrieval** with an inverted index (a map from each term to the documents that contain it), scored with BM25 over title, description, category and reviews.
- **Embedding retrieval** with a two-tower model (query encoder, item encoder) and an approximate nearest-neighbor index.
- Run both in parallel and merge. A first relevance score can be a weighted sum of term match, item popularity, intent match, category match and personalization.

**Ranking** (precision: from ~100K to ~500, then to the final order).
- **Stage 1:** a cheap pointwise model (logistic regression or small gradient-boosted trees), microseconds per item.
- **Stage 2:** a pairwise or listwise learning-to-rank model on the top few hundred.

**Blender.** Builds the results page from several sources (text search, visual search, sponsored results).

**Filter.** Removes inappropriate, out-of-stock or policy-violating items and promotes diversity. Use rules, or a P(inappropriate) classifier trained on rater labels and user reports; see [harmful content detection](./mlsd-harmful-content.md).

## 6. Data and features

| Group | Features |
| --- | --- |
| User | ID, demographics, location, purchase and click rates, category interests |
| Context | Device, time of day, previous queries in the session, trending items |
| Query | Embedding, intent and category, historical engagement for this query |
| Item | Title and description (text and embeddings), category, review count and rating, price, popularity, engagement radius |
| User × item | Shipping distance, past engagement with this item or brand |
| Query × item | BM25 and TF-IDF match on title, description and category; unigram and bigram matches; historical CTR of this item for this query |

## 7. Models and training data

| Approach | How it works | Trade-off |
| --- | --- | --- |
| Pointwise | Score each `(query, item)` → P(relevant) | Simple; ignores relative order |
| Pairwise | Learn whether item A should rank above item B; minimize inversions | Closer to ranking; costlier |
| Listwise | Optimize a list metric such as nDCG directly | Best fit for the metric; most complex |

- **Stage 1 (pointwise):** positives are engaged results (click, dwell > T, add to cart, purchase); negatives are unengaged impressions plus random items from deep result pages. One positive and one negative per query gives ~10M examples per day. Train on at least a week to capture weekly cycles, and split by time (for example, first two weeks train, last week validate).
- **Stage 2 (pairwise):** **LambdaMART** (gradient-boosted trees with a LambdaRank objective) or a neural LambdaRank model, evaluated by nDCG. Graded labels can come from human raters (accurate but expensive: 10 raters × 10 results × 100K queries = 10M labels) or from engagement: impression only = 0, click = 1, long dwell = 2, add to cart = 3, purchase = 4.
- **Position bias.** Users click higher results regardless of relevance. Correct for it with randomized top results, inverse-propensity weighting, or a position feature that is fixed at serving time.

## 8. Evaluation, rollout, and monitoring

- Validate offline on a human-rated query set, then run shadow traffic against the current system.
- A/B test with a pre-registered primary metric (query success rate) and guardrails (p99 latency, reformulation rate); ramp 1% → 10% → 50%.
- Keep the previous model deployable for instant rollback.
- Shard and replicate the inverted and vector indexes; cache popular queries.
- Monitor nDCG on the rated set, click metrics by query segment, and index freshness. Retrain regularly on fresh logs.

## 9. 2026 update

- **Hybrid retrieval is the default.** Lexical plus dense retrieval, with learned sparse models (SPLADE-style) and cross-encoder rerankers on the top results.
- **LLM query understanding.** LLMs rewrite and expand queries, extract attributes ("red running shoes under $100" → filters), and handle long conversational queries.
- **LLM relevance labels.** LLM judges, calibrated against human raters, produce graded labels at a scale human rating cannot.
- **Generative answers.** Many sites add a generated summary or shopping assistant above the results; it is a RAG system over the same retrieval stack. See [AI System Design](../ml-system-design.md).

## 10. Follow-up questions

- How do you handle queries with no results, or misspelled queries?
- How do you rank new items with no engagement history?
- How do you blend sponsored results without hurting relevance?
- How do you evaluate a ranking change for rare, long-tail queries?
- When would you add a cross-encoder reranker, and what does it cost in latency?
