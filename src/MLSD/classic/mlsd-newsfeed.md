# News Feed Ranking

[← Back to Classic ML System Design](../classic-ml-system-design.md)

> Rank the recent, unseen posts from a user's network so the most engaging ones appear first. **Core pattern:** multi-task engagement prediction with a weighted value score.

## 1. Clarify the problem

- What is the business objective: engagement, time well spent, or long-term retention?
- Does the feed show only posts, or also activities such as "a friend liked this"?
- Which engagement types exist (like, comment, share, click, hide), and which matter most?
- Are ads blended into the feed? (Assume a separate system inserts them.)
- Which content types appear: text, images, video?
- Is personalization required? (Yes.)
- How do we collect negatives: impressions without engagement, hides, quick skips?
- Do we need continual training?

## 2. Requirements and scale

| Requirement | Target |
| --- | --- |
| Use case | Personalized ranked feed when the user opens or refreshes the app |
| Latency | About 200 ms from refresh to ranked results |
| Scale | ~5B users, ~2B daily active users, ~2 refreshes per user per day |
| Constraints | Privacy regulation; integrity rules (misinformation, harmful content) |

Data sources: users, posts, user–post interactions, and the user–user graph.

## 3. Frame it as an ML task

- **Objective:** maximize a weighted sum of predicted engagements. Explicit reactions are strong but sparse signals; implicit ones (clicks, dwell time) are plentiful but noisy. A typical weighting is share > comment > like > click, with a negative weight on hide.
- **Input → output:** `user_id` → a ranked list of unseen posts, sorted by the value score.
- **Approach:** pointwise learning to rank with a **multi-task** classifier that predicts P(click), P(like), P(comment), P(share), and P(hide) at once.

## 4. Metrics

| Offline | Online |
| --- | --- |
| ROC-AUC and log loss per task | CTR and per-reaction rates (like, comment, share) |
| Calibration per task (needed because heads are combined by weights) | Time spent and sessions per user |
| | User-satisfaction surveys; hide and report rates as guardrails |

## 5. Data and features

| Entity | Features | Representation |
| --- | --- | --- |
| Post | Text, images or video, hashtags, age, reaction counts | Text → pretrained language-model embedding; media → pretrained image or video encoder; hashtags → token embeddings; age → bucketized |
| User | ID, demographics, device, time of day, location, engagement history | ID → embedding; context → one-hot or bucketized; history → aggregates |
| User × author | Connection type, past reactions to this author | Counts and rates, scaled |
| User × post | Prior impressions, dwell time | Dense features |

Labels come from interaction logs: one binary label per task, plus dwell time as a regression target. Downsample negatives to handle imbalance.

## 6. Models

Use a neural network: it handles unstructured inputs, learns ID embeddings, and can fine-tune the pretrained encoders used for features.

| Option | Pros | Cons |
| --- | --- | --- |
| N independent classifiers | Simple, isolated | Expensive to train and serve; sparse tasks get little data |
| **Multi-task network** (chosen) | Shared layers learn common structure; sparse tasks borrow signal from dense ones; one model to serve | Tasks can conflict; needs loss weighting |

Architecture: shared layers over all features, then one head per task.

**Passive users** rarely react, so all their reaction probabilities are near zero. Add two heads that capture implicit interest: dwell time (regression) and P(skip), where a skip is fewer than t seconds on the post.

**Loss:** L = Σ wₜ · Lₜ over tasks, with cross-entropy for the binary heads and MSE, MAE or Huber loss for dwell time.

## 7. Serving architecture

1. **Candidate retrieval.** Fetch unseen posts from friends, followed pages and groups, plus a pool of recommended posts, filtered by integrity rules.
2. **Ranking.** Fetch features (batch features from a feature store, streaming counts for fresh posts), predict all heads, and combine them into the value score.
3. **Re-ranking.** Apply business rules: diversity across authors and formats, freshness, and integrity demotions.
4. **Continual learning.** Fine-tune on fresh logs; deploy only if offline metrics improve.

## 8. Evaluation, rollout, and monitoring

- A/B test on time spent and sessions, with guardrails on hides, reports and latency.
- Monitor per-head calibration, feature freshness, and engagement drift.
- Watch for data leakage, catastrophic forgetting during fine-tuning, and **position bias** in training labels (top slots get more clicks regardless of quality).

## 9. 2026 update

- **Sequence models over user history.** Transformer-based rankers that read long sequences of a user's past actions now replace many hand-built aggregate features.
- **Content understanding with foundation models.** Multimodal models produce post embeddings and topic labels that feed retrieval, ranking and integrity.
- **Beyond engagement.** Value models increasingly include long-term satisfaction and survey-based "worth your time" signals to reduce engagement bait.
- **LLM-generated labels.** LLM judges help label quality and integrity at scale; calibrate them against human raters.

## 10. Follow-up questions

- How do you choose the weights that combine the task heads? How would you tune them online?
- How do you handle viral posts and celebrity posts that dominate candidate pools?
- How do you rank for a brand-new user with no history?
- How do you correct for position bias in the training data?
- How often should the model update, and what breaks if it updates too often?
