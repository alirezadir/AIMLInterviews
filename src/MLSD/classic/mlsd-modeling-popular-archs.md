# Classic ML Modeling and Retrieval Building Blocks

[← Back to Classic ML System Design](../classic-ml-system-design.md)

> Part of the [Classic ML System Design](../classic-ml-system-design.md) track. For transformer, LLM, and diffusion architectures, see [GenAI and LLM Fundamentals](../../genai/llm-fundamentals.md).

These are the architectures and serving components that recur across recommendation, ranking, search, and perception designs. For each one, know what problem it solves and its main trade-off.

## Recommendation and ranking architectures

- **Multi-stage funnel.** Candidate generation narrows millions of items to hundreds with cheap models. Ranking then scores those candidates with a heavier model, and a final re-ranking stage applies business rules, diversity, and freshness. This keeps latency bounded while using an expressive ranker.
- **Two-tower model.** A user (or query) tower and an item tower produce embeddings, and relevance is their dot product. Item embeddings can be precomputed and indexed for nearest-neighbor retrieval. The trade-off is that the towers cannot model fine-grained user–item interactions.
- **Wide and deep.** A linear "wide" part memorizes sparse feature crosses, while a "deep" part generalizes through embeddings. It is a classic ranking baseline.
- **Deep & Cross Network (DCN).** Cross layers learn explicit feature interactions of bounded degree, replacing hand-made crosses.
- **Multi-task learning.** One shared model predicts several outcomes (click, like, share, watch time) with task-specific heads. A final score combines them. MMoE and PLE reduce negative transfer between tasks.
- **Sequence models for users.** Transformers or GRUs over a user's recent actions capture short-term intent (for example, SASRec and BERT4Rec).

## Representation learning

- **Encoder, decoder, and encoder–decoder models.** Encoders (BERT) produce representations for classification and retrieval. Decoders (GPT) generate text. Encoder–decoders (T5) map input sequences to output sequences.
- **Contrastive learning.** Pull matching pairs together and push in-batch negatives apart, as in CLIP or SimCLR. This is how most retrieval embeddings are trained.
- **Knowledge distillation.** Train a small student to match a large teacher's soft predictions. Use it to meet serving latency budgets. See the [distillation topic page](../../genai/topics/distillation.md).

## Computer vision: object detection

- **Two-stage detectors** (Faster R-CNN). A region proposal network suggests candidate boxes from anchors, then a second network classifies each region and refines its box. These are accurate but slower.
- **One-stage detectors** (YOLO, SSD, RetinaNet). They predict boxes and classes in one forward pass over a grid or anchor set. They are fast enough for real time, and focal loss (RetinaNet) closes much of the accuracy gap on small or rare objects.
- **Transformer detectors** (DETR and successors). They predict a set of boxes directly with bipartite matching, which removes anchors and non-maximum suppression.
- **Metrics.** A detection counts as correct when its IoU with a ground-truth box exceeds a threshold. Average precision (AP) summarizes the precision–recall curve, and mAP averages AP over classes (and often over IoU thresholds from 0.5 to 0.95).

## Embedding retrieval service

Most search and recommendation designs include the same serving path:

1. **Embedding generation.** Encode new items in batch or on arrival, and encode the query or user at request time.
2. **Indexing.** Store item embeddings in an approximate nearest-neighbor (ANN) index. Update it incrementally as items arrive and are deleted.
3. **Nearest-neighbor search.** Exact search is O(N·d) per query, which is too slow at scale. ANN methods trade a little recall for large speedups:
   - **Graph-based** (HNSW): high recall and fast queries, but memory-heavy.
   - **Clustering-based** (IVF): search only the nearest clusters.
   - **Quantization** (PQ, ScaNN): compress vectors to cut memory, at some accuracy cost.
   - **Locality-sensitive hashing** and **tree-based** methods: simpler, but usually weaker at high dimensions.
4. **Filtering and ranking.** Apply metadata and permission filters, then pass the candidates to the ranker.

Discuss recall@k against exact search, index build and refresh time, memory per vector, and how to handle deletions.
