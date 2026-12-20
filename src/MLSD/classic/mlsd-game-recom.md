# Game Recommendation

[← Back to Classic ML System Design](../classic-ml-system-design.md)

> Recommend games to buy or play on a game store's homepage. **Core pattern:** the same three-stage funnel as [video recommendation](./mlsd-video-recom.md), adapted to a small, paid catalog where purchases and playtime are the key signals.

This page focuses on what differs from video recommendation. For the shared funnel, two-tower retrieval and re-ranking details, see [Video Recommendation](./mlsd-video-recom.md).

## 1. Clarify the problem

- Which surface: store homepage, "more like this", or a library page? Assume the homepage.
- What is the objective: purchases, playtime, or long-term retention?
- Are games free, paid, or both? Are there discounts and bundles?
- Which platforms (PC, console, handheld)? Recommendations must be playable on the user's devices.
- Can users have friends, wishlists and reviews on the platform?
- What data do we log: impressions, store-page visits, wishlist adds, purchases, playtime?

## 2. Requirements and scale

| Requirement | Target |
| --- | --- |
| Catalog | ~100K games: small next to video, but each item matters more |
| Users | Tens of millions of daily active users, worldwide |
| Latency | ~200 ms for the homepage |
| Constraints | Age ratings by region; platform compatibility; paid items, so recommendations carry purchase risk |

## 3. Frame it as an ML task

| Objective | Problem |
| --- | --- |
| Maximize clicks | Store-page visits without purchases |
| Maximize purchases | Ignores whether people enjoy what they bought; refunds |
| Maximize playtime | Biased toward long or grind-heavy games |
| **Maximize relevant games** (purchase or wishlist, plus playtime above a threshold, plus positive reviews) | Chosen: balances buying and enjoying |

- **Input → output:** `user_id` (plus context) → ranked list of games with scores.
- **Labels:** positive if the user bought or wishlisted the game and played at least X hours, or reviewed it positively; negatives are impressions with no action, and refunds.

## 4. Metrics

| Offline | Online |
| --- | --- |
| Precision@k, recall@k, mAP | Purchase and wishlist conversion per impression |
| Diversity across genres and price tiers | Playtime in the first two weeks after purchase |
| | Refund rate and negative reviews (guardrails) |

## 5. Data and features

| Source | Features |
| --- | --- |
| User | ID, age, language, country, platforms owned, friends |
| Game | ID, title, description, genre, tags, developer, publisher, release date, price and discount, rating and review counts, platform support, age rating |
| User × game | Store-page visits, wishlist, purchase, playtime, achievements, review, refund |
| Social | Games friends own and play, friends' recent playtime |
| Context | Time of day, day of week, device, active sales |

**Game-specific signals worth mentioning.** Beyond metadata, games produce behavioral data that video does not:

- **Engagement:** session length, play frequency, and retention (does the user come back to the game after a week?).
- **Gameplay:** progress, levels completed, achievements, and the strategies or actions a player uses.
- **Social interactions:** playing with friends, forming groups or alliances, sharing resources, and chat activity.
- **Player preferences:** which game features (genre, mechanics, multiplayer, difficulty) a player gravitates to.

**Representation.** IDs, language and city → learned embeddings; gender and age bucket → one-hot; price → normalized or bucketized; title and description → a pretrained text encoder such as BERT, optionally fine-tuned on game text; tags → averaged token embeddings (for example CBOW-style).

Public data such as the [Steam games dataset](https://www.kaggle.com/datasets/trolukovich/steam-games-complete-dataset) has these fields and is useful for practice.

## 6. Models

- **Candidate generation:** a two-tower model over user history and game metadata, plus sources for popular, new releases, on-sale, and friends-are-playing games. With a catalog this small, you can sometimes score every game directly and skip ANN retrieval.
- **Ranking:** a multi-task model predicting P(store visit), P(purchase or wishlist) and expected playtime, combined into one score. Price and discount features matter much more than in video.
- **Re-ranking:** filter games the user already owns or cannot run; apply age ratings; diversify genres and price points; boost games friends play.

### Candidate generation options

| Option | Pros | Cons |
| --- | --- | --- |
| Matrix factorization | Fast to train (two embedding matrices) and serve (static embeddings) | Uses interactions only, so no profile or language features; new-user cold start |
| **Two-tower network** (chosen) | Uses profile and search history; handles new users | Costlier training and serving |

## 7. Evaluation, rollout, and monitoring

- A/B test on purchases and early playtime, with refund rate as a guardrail.
- **Cold start for new releases:** rely on content features (genre, tags, trailer embeddings) and editorial or developer signals until interaction data arrives.
- **Seasonality:** large sales events shift behavior sharply; evaluate on comparable periods.

### Other extensions to discuss

- **Exploration vs. exploitation:** multi-armed bandits give new or niche games some traffic while maximizing reward.
- **Position and selection bias:** detect and correct them in the training logs.
- **Negative feedback:** use dislikes, "not interested", and refunds as explicit negatives.
- **Sequential behavior:** model the order of games played (session embeddings, or a sequence model over recent plays) to capture short-term intent.
- **Query-aware recommendations:** if the user typed a query, combine query, item and developer embeddings with an attention layer over the user's history.

## 8. 2026 update

- **Content embeddings from trailers and screenshots** via multimodal models help cold-start games.
- **LLM summaries of reviews** feed both ranking features and the store page ("players say…").
- **Conversational discovery:** some stores add an assistant that turns "a cozy co-op game under $20" into filters plus retrieval; it reuses the same candidate generation.

## 9. Follow-up questions

- How would you use playtime when it is heavily skewed by a few long games?
- How do you avoid recommending games a user already owns on another store?
- How would you rank during a big sale, when price drives most behavior?
- How do friends' activities change the design, and what are the privacy limits?

## Further reading

- [Content-based game recommender (Kaggle)](https://www.kaggle.com/code/fetenbasak/content-based-recommendation-game-recommender)
- [Steam reviews NLP analysis (Kaggle)](https://www.kaggle.com/code/greentearus/steam-reviews-nlp-analysis)
- [Collaborative denoising autoencoder on Steam data (Kaggle)](https://www.kaggle.com/code/krsnewwave/collaborative-denoising-autoencoder-steam)
- [User-based CF, item-based CF and matrix factorization](https://github.com/manandesai/game-recommendation-engine)
- [Collaborative filtering and content-based game recommendation](https://github.com/AudreyGermain/Game-Recommendation-System)
