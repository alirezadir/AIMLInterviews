# Video Recommendation

[← Back to Classic ML System Design](../classic-ml-system-design.md)

> Recommend personalized videos on a video platform's homepage. **Core pattern:** multi-source candidate generation (two-tower retrieval) → multi-task ranking → re-ranking, the standard three-stage recommender funnel.

## 1. Clarify the problem

- Which surface: homepage feed, "up next", or search? Assume the homepage, with no query.
- What is the business objective: watch time, satisfaction, or subscriptions?
- Personalized, or "similar to this video"? Personalized.
- Where are users? Worldwide, so multiple languages.
- Are there playlists, "watch later" lists or subscriptions we can use?
- Can we log impressions, clicks, watch time, likes and dislikes?
- Do videos have titles, descriptions and tags? Can we process video content?

## 2. Requirements and scale

| Requirement | Target |
| --- | --- |
| Catalog | ~100M videos (sometimes billions), thousands uploaded per minute |
| Users | ~100M daily active users |
| Latency | ~200 ms for the homepage |
| Constraints | Age and region restrictions; integrity policies; privacy |

## 3. Frame it as an ML task

Possible objectives, and why most fall short alone:

| Objective | Problem |
| --- | --- |
| Maximize clicks | Rewards clickbait |
| Maximize completed videos | Biased toward short videos |
| Maximize total watch time | Rewards long, low-quality videos and binge loops |
| **Maximize relevant videos**, where relevance combines explicit and implicit signals (like, share, watching at least half) | Chosen: gives control over which signals count |

- **Input → output:** `user_id` (plus context) → a ranked list of videos with relevance scores.
- **Labels:** positive if the user liked the video or watched at least X% of it; negatives are sampled impressions with no engagement, corrected with importance sampling.

## 4. Metrics

| Offline | Online |
| --- | --- |
| Precision@k, recall@k, mAP | CTR (with care: clickbait) |
| Diversity and coverage of the recommended set | Watch time, completed videos, sessions per user |
| | Explicit feedback: likes, dislikes, "not interested", satisfaction surveys |

## 5. Approach and architecture

| Approach | Pros | Cons |
| --- | --- | --- |
| Content-based filtering | No interaction data needed; handles new videos; captures niche interests | Needs content understanding; struggles to discover new interests |
| Collaborative filtering (user–user or item–item) | No domain knowledge; finds new interests; cheap | Cold start for new users and videos; weak on niche interests |
| **Hybrid** (chosen) | Combines both strengths | More components to run |

Three stages keep latency low while scaling to a huge catalog:

```
Candidate generation (millions → thousands) → Ranking (thousands → hundreds) → Re-ranking (final list)
```

- **Candidate generation** merges several sources: a two-tower relevance model, popular videos, trending videos, and subscriptions.
- **Ranking** uses a heavier model on the merged candidates, so precision is high without hurting latency.
- **Re-ranking** applies business rules and policies.

## 6. Data and features

| Source | Features | Representation |
| --- | --- | --- |
| User | ID, age, gender, language, city, country, timezone | IDs and language → learned embeddings; age and gender → one-hot |
| Video | ID, title, description, tags, duration, language, upload date, likes, views, channel | Text → pretrained text encoder; tags → token embeddings; content → pretrained video encoder; counts → normalized or bucketized |
| User × video | Watches, likes, impressions, search history, time since last watch | Averaged embeddings of watched and impressed videos; counts and recency |
| Context | Time of day, day of week, device | One-hot or bucketized |

Clean the data first: deduplicate, fill missing values, normalize.

## 7. Models

### Candidate generation: two-tower network

| Option | Pros | Cons |
| --- | --- | --- |
| Matrix factorization | Fast to train and serve | Uses interactions only; new-user cold start |
| **Two-tower network** (chosen) | Uses user features and history; handles new users | More expensive to train |

A user tower encodes user features into an embedding u; a video tower encodes video features into vᵢ. Their similarity is the relevance score. Train with cross-entropy (sampled softmax) over each positive and sampled negatives, with a correction for popular items being sampled more often. At serving time, retrieving the top k videos is a nearest-neighbor search, so use an approximate nearest-neighbor (ANN) index.

### Ranking: multi-task network

Predict several outcomes at once (click, watch time, like, dislike) with shared layers and one head per task, then combine the heads into one score. A feed-forward network or a Deep & Cross Network (DCN) works well. Key features: embeddings of the candidate and of recently watched videos, video statistics, language match, user profile, and search history. See [Recommending What Video to Watch Next](https://daiwk.github.io/assets/youtube-multitask.pdf) for a published multi-task design.

### Re-ranking

Rules or small models for: age and region restrictions, freshness boosts, deduplication, diversity across channels and topics, and clickbait or harmful-content demotion.

## 8. Evaluation, rollout, and monitoring

- A/B test on watch time and satisfaction, with guardrails on dislikes, "not interested" and latency.
- **Cold start.** New users: the two-tower model still uses profile and context features. New videos: give them exploration traffic, then fine-tune on the data collected.
- **Exploration.** Use multi-armed bandits or a small exploration slice so the system keeps learning about new videos and interests.
- **Bias.** Correct for position bias and selection bias in the training logs.
- Retrain or fine-tune frequently; watch for seasonality.

## 9. 2026 update

- **Generative retrieval.** Some systems represent each video with a semantic ID (a short code learned from content embeddings) and retrieve by generating IDs with a sequence model.
- **Sequential recommenders.** Transformer models over the user's watch sequence now drive both retrieval and ranking in large systems.
- **Multimodal content embeddings.** Foundation models encode frames, audio and transcripts, which helps cold-start videos.
- **LLM-assisted evaluation.** LLM judges rate recommendation quality and explain "why this video", calibrated against user surveys.

## 10. Follow-up questions

- How would you combine the task heads into one ranking score?
- How do you avoid filter bubbles while keeping engagement?
- How would the design change for short-form video with an infinite scroll?
- How do you add negative feedback such as "not interested"?
- How do you serve recommendations when a user has only typed a query?

## Further reading

- [Deep Neural Networks for YouTube Recommendations](https://storage.googleapis.com/pub-tools-public-publication-data/pdf/45530.pdf)
- [Recommending What Video to Watch Next: A Multitask Ranking System](https://daiwk.github.io/assets/youtube-multitask.pdf)
