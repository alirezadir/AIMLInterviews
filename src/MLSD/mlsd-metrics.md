# Metrics for AI and ML System Design

[← Back to Classic ML System Design](./classic-ml-system-design.md)

Pick metrics in layers: the user or business outcome, model or retrieval quality, safety, and system cost and latency. For each primary metric, name a counter-metric that must not regress. See [Section 4 of the system design guide](./ml-system-design.md#4-define-success-before-components) for the full scorecard.

## GenAI, RAG, and agent metrics

| Metric | What it measures | Notes |
| --- | --- | --- |
| Task success / resolution rate | Did the user's task get done? | The primary outcome for assistants and agents. |
| Faithfulness (groundedness) | Are the answer's claims supported by the retrieved context? | Measure with claim-level checks or a calibrated LLM judge. |
| Answer relevance | Does the answer address the question? | Can be high even when the answer is unfaithful. |
| Context relevance / precision | Is the retrieved context on topic? | Low values waste tokens and distract the model. |
| Citation correctness | Do citations support the sentences they are attached to? | Key for enterprise and regulated domains. |
| Pairwise win rate | How often a new version beats the baseline | Use human or judge comparisons with randomized order. |
| Tool-call validity | Share of tool calls with valid names and arguments | A leading indicator of agent failures. |
| Step efficiency | Steps, tokens, and cost per successful task | Catches loops and overthinking. |
| Safety rate | Harmful output, privacy leakage, or unauthorized actions per 1,000 requests | Usually a hard release gate. |
| TTFT / TPOT | Time to first token and time per output token | Core LLM latency SLOs. |

## Retrieval and ranking metrics (offline)

| Metric | Definition | Use when |
| --- | --- | --- |
| Recall@k | Relevant items in the top k ÷ all relevant items | Candidate generation and RAG retrieval, where missing items is the main risk. |
| Precision@k | Relevant items in the top k ÷ k | Only the first screen of results matters. |
| MRR | $\frac{1}{m}\sum_i \frac{1}{\text{rank}_i}$, using the rank of the first relevant item | There is one correct answer, as in navigational search or QA. |
| mAP | Mean over queries of average precision | Relevance is binary and the whole ranking matters. |
| nDCG@k | $\text{DCG@k} / \text{IDCG@k}$, where $\text{DCG@k} = \sum_{i=1}^{k} \frac{2^{rel_i} - 1}{\log_2(i+1)}$ | Relevance is graded and order matters. |

Recall@k and precision@k ignore order inside the top k. Prefer MRR, mAP, or nDCG to evaluate ranking quality.

- **Which one?** MRR when only the first relevant result matters; mAP when relevance is binary; nDCG when relevance is graded. Ads ranking usually uses normalized cross-entropy instead (below).
- **How DCG works.** Each item has a graded relevance score. DCG sums those scores down the list but divides each by a logarithmic discount of its position, so relevant items near the top count most. nDCG divides by the DCG of the ideal ordering, so scores from different queries are comparable (1.0 is a perfect ranking).
- **mAP in practice.** Average precision is computed per query (or user), then averaged across queries, which gives one number for a diverse query set.

## Classification metrics (offline)

- **Precision, recall, F1, PR-AUC, and ROC-AUC.** Use PR-AUC when positives are rare. ROC-AUC can look good on heavily imbalanced data.
- **Cross-entropy (log loss).** Binary: $-[y\log p + (1-y)\log(1-p)]$. Multiclass: $-\sum_c y_c \log p_c$. It rewards calibrated probabilities, not just correct ordering.
- **Normalized cross-entropy (NCE).** The model's log loss divided by the log loss of a baseline that always predicts the average rate. Values below 1 beat the baseline. It is a common metric for ads click prediction.
- **Calibration.** Reliability diagrams and expected calibration error. Calibration matters whenever scores feed auctions, thresholds, or downstream ranking.

## Online metrics

- **Click-through rate (CTR):** clicks ÷ impressions, where an impression is one display of the item (an ad shown, a result listed, a recommendation rendered). It is widely used for ads, search results, and recommendations, but it is easy to move and easy to game, so pair it with longer-term metrics.
- **Conversion rate:** the share of users who complete a target action, such as a purchase or signup.
- **Engagement:** dwell time, watch time, likes, shares, and comments.
- **Retention:** daily or weekly active users and return rate. These are slower to move but closer to long-term value.
- **Time on page / dwell time:** how long users spend with the content after a click; a better relevance signal than the click alone.
- **Negative signals:** hides, reports, unsubscribes, bounce rate (users who leave without any further action), and escalation to a human.
- **Revenue and ROI:** revenue per session or per search, and, for campaigns, revenue generated relative to cost.
- **System metrics:** p50/p95/p99 latency, availability, throughput, and cost per request.

Run A/B tests with a pre-registered primary metric, guardrail metrics, and a power calculation. Watch for novelty effects and network effects between treatment and control users.
