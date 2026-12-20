# Ads Click Prediction

[← Back to Classic ML System Design](../classic-ml-system-design.md)

> Predict the probability that a user clicks an ad, so the ad system can rank and price ads. **Core pattern:** calibrated pointwise CTR prediction inside a retrieval → ranking → auction funnel.

## 1. Clarify the problem

- What is the business objective: clicks, conversions, or advertiser value per impression?
- Which ad formats are in scope: display, video, or sponsored posts in a feed?
- Do we have negative feedback signals, such as "hide ad" or "block advertiser"?
- Is there an ad fatigue rule, for example not showing an ad again for X days after the user ignores it?
- What interaction data can we train on, and are there privacy limits on it?
- How fresh must the model be? Do we need continual training?
- How do we define negatives: no click within t seconds of the impression, or explicit negative feedback?

## 2. Requirements and scale

| Requirement | Target |
| --- | --- |
| Use case | Pick and order the ads shown in a slot from many eligible candidates |
| Latency | Tens of milliseconds for ranking, inside the overall ad request budget |
| Scale | Billions of impressions per day; millions of active ads |
| Freshness | New ads and campaigns appear continuously; models retrain or fine-tune at least daily |
| Constraints | Privacy regulation, advertiser targeting rules, budget pacing, limited user attention |

Data sources: impression and click logs, ad content and metadata, user profiles, and request context. Clicks are cheap, plentiful labels; conversions are sparse and delayed.

## 3. Frame it as an ML task

- **Input:** a `<user, ad, context>` triple.
- **Output:** P(click). Because ads are priced on the prediction (expected value = bid × pCTR), the probability must be **calibrated**, not just well ordered.
- **Approach:** pointwise learning to rank as binary classification. Sort candidates by expected value, then apply auction and business rules.

## 4. Metrics

| Offline | Online |
| --- | --- |
| Log loss (cross-entropy) | CTR = clicks / impressions |
| Normalized cross-entropy (NCE): log loss divided by the log loss of predicting the average CTR | Conversion rate = conversions / impressions |
| Calibration: predicted CTR / observed CTR, overall and per segment | Revenue lift over a control |
| AUC, for ordering quality | Hide or negative-feedback rate |

NCE is the standard offline metric because it is comparable across datasets with different base CTRs. AUC alone is misleading here, since it ignores calibration.

## 5. Data and features

**Labels.** Positive: the user clicks within t seconds of the impression. Negative: an impression with no click in that window. Downsample negatives for training, then correct the predicted probabilities for the sampling rate.

| Entity | Features | Representation |
| --- | --- | --- |
| Ad | Ad, advertiser and campaign IDs; category; image or video; historical impressions and clicks | IDs → learned embeddings; media → pretrained encoder embeddings; counts → normalized dense features |
| User | User ID; demographics; device; time of day; location; historical CTR and recent clicks | IDs → embeddings; context → one-hot or bucketized; history → aggregates or sequence models |
| User × ad | Past interactions with this advertiser or category, dwell time | Crossed or counted features |

Dynamic features (impression and click counts) change by the minute and come from a streaming feature store. Static features (ad image, category) are computed in batch.

## 6. Models

| Model | Strength | Weakness |
| --- | --- | --- |
| Logistic regression | Fast, calibrated, a strong baseline | Cannot learn feature interactions on its own |
| LR + manual feature crosses | Captures known interactions | Needs domain knowledge; cross space explodes |
| GBDT (+ LR on leaf indices) | Good on dense features; interpretable | Poor at continual training; cannot learn ID embeddings |
| Factorization machines | Learn pairwise interactions through feature embeddings: ŷ = w₀ + Σ wᵢxᵢ + ΣΣ ⟨vᵢ, vⱼ⟩xᵢxⱼ | Only second-order interactions |
| DeepFM | FM for pairwise interactions plus an MLP for higher-order ones | More to tune and serve |
| Deep & Cross Network (DCN-v2) | Cross layers learn bounded-degree interactions explicitly; the deep tower learns the rest | Heavier than FM-style models |

Start with logistic regression as the baseline, then move to DeepFM or DCN-v2. Train with binary cross-entropy. Use a time-based split so evaluation never sees the future.

## 7. Serving architecture

1. **Candidate retrieval.** Filter by advertiser targeting (age, location, interests), budget, and policy; then retrieve candidates by embedding similarity.
2. **Ranking.** Fetch features, score pCTR (and pCVR if needed), and compute expected value.
3. **Re-ranking and auction.** Apply diversity, frequency caps, and the auction (for example generalized second price).
4. **Continual learning.** Fine-tune on fresh logs several times a day; deploy only if offline NCE and calibration improve.

## 8. Evaluation, rollout, and monitoring

- A/B test on revenue, CTR, and advertiser ROI, with guardrails on hide rate and latency.
- Monitor calibration per segment, feature freshness, and prediction drift.
- Watch for **data leakage** (features computed with information from after the impression) and **catastrophic forgetting** when fine-tuning only on recent data.

## 9. 2026 update

- **Sequence and transformer rankers.** Large ads systems now model long user-action sequences with transformer-based rankers instead of hand-built aggregates.
- **Foundation-model embeddings.** Ad creatives and landing pages are encoded with multimodal foundation models; these embeddings feed both retrieval and ranking.
- **Generative retrieval.** Some systems retrieve ads by generating semantic IDs instead of nearest-neighbor search.
- **Privacy-driven signal loss.** Fewer third-party identifiers mean more weight on first-party and contextual signals, and on modeled conversions.

## 10. Follow-up questions

- Why does calibration matter more for ads than for a feed ranker? How do you recalibrate after negative downsampling?
- How would you predict conversions when the label arrives days after the click?
- How do you handle a brand-new ad with no history (cold start)?
- How would you detect that a fresh model regressed for one advertiser segment?
