# People You May Know (Friend Recommendation)

[← Back to Classic ML System Design](../classic-ml-system-design.md)

> Recommend people a user is likely to connect with on a social network. **Core pattern:** link prediction on the social graph, with friends-of-friends candidate generation and a graph neural network scorer.

## 1. Clarify the problem

- What is the business objective: connections formed, or engagement that follows a connection?
- Where does PYMK appear: a dedicated page, a feed module, or after sign-up?
- Are connections symmetric (friends) or one-way (followers)? Assume symmetric.
- What signals beyond the graph exist: schools, workplaces, skills, contacts?
- How dynamic is the graph? Can recommendations be precomputed daily?
- How do we define negatives: impressions with no request, or dismissed suggestions?

## 2. Requirements and scale

| Requirement | Target |
| --- | --- |
| Use case | Ranked list of suggested people for a user |
| Scale | ~1B users; ~1,000 connections per user on average |
| Latency | Precomputed for active users, so serving is a lookup |
| Constraints | Privacy (some signals, such as contact uploads, need consent); no suggestions that reveal sensitive relationships |

## 3. Frame it as an ML task

- **Objective:** maximize connections formed (requests sent *and* accepted).
- **Input → output:** `user_id` → ranked list of candidate users.
- **Two framings:**
    - **Pointwise ranking:** a binary classifier on `(user_i, user_j)` features → P(connection). Simple, but it ignores graph structure beyond hand-built features.
    - **Graph link prediction (chosen):** learn node embeddings from the social graph and predict whether an edge will form.

## 4. Metrics

| Offline | Online |
| --- | --- |
| ROC-AUC for edge prediction | Friend requests sent per user over X days |
| mAP or recall@k for the ranked list | Requests **accepted** per user over X days (the primary metric) |
| | Guardrails: suggestion dismissals and reports |

## 5. Data and features

| Source | Features |
| --- | --- |
| User | ID, demographics, location, education and work history (standardized, for example "CS" = "Computer Science"), account age, number of connections, followers and pending requests, activity level |
| User–user connection | Connection type, timestamp, location where it formed |
| User–user affinity | Mutual connections (time-discounted), shared schools or companies, industry and major similarity |
| User–user interaction | Profile views, likes, comments and messages between the pair, with timestamps |

## 6. Models

Use a **graph neural network** (for example GraphSAGE). It takes node and edge features plus the graph, outputs an embedding per user, and scores a candidate pair by embedding similarity.

**Training data from graph snapshots.** Take the graph at time t, compute features, and label pairs by whether an edge exists at time t + 1. Positives are new edges; negatives are sampled non-edges, with some hard negatives from friends-of-friends who did not connect.

A personalized random walk (for example personalized PageRank from the user) is a strong, cheap baseline.

## 7. Serving architecture

1. **Candidate generation.** Friends of friends: about 1,000 × 1,000 = ~1M candidates per user, deduplicated and filtered (existing connections, blocked users).
2. **Lightweight ranker.** Narrow the ~1M to a few thousand with cheap features (mutual-friend count, shared affiliations).
3. **GNN scoring.** Score the remaining candidates by embedding similarity.
4. **Re-ranking.** Business rules: diversity of sources, no repeated dismissed suggestions, privacy filters.
5. **Precompute** PYMK lists daily for active users and store them in a key-value store; serve with a lookup.

## 8. Evaluation, rollout, and monitoring

- A/B test on accepted requests, with guardrails on dismissals, reports and spam requests.
- **Delayed feedback:** a request may be accepted days later, so wait before counting negatives.
- **Bias:** popular users accumulate suggestions and connections (rich get richer); cap exposure and monitor distribution.

## 9. 2026 update

- **Scalable graph learning.** Production systems use sampled GNNs or graph transformers trained on billions of edges, often with embeddings shared across products.
- **Unified embeddings.** The same user embeddings frequently serve feed, groups and PYMK, so changes need cross-product evaluation.
- **Privacy expectations.** Regulators and users scrutinize "how did they know?" suggestions; signals such as contact uploads and location need explicit consent and auditing.

## 10. Follow-up questions

- How would you handle a brand-new user with no connections?
- How do you avoid suggesting people a user would not want to see (an ex, an abuser)?
- How would you adapt the design for one-way follows instead of symmetric friendships?
- How do you keep precomputed lists fresh when someone just made several new connections?
