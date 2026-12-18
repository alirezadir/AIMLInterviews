# Classic ML System Design

[← Back to all modules](../../README.md#classic-ml-track)

> **Classic ML track.** For AI engineering roles, start with the [AI System Design guide](./ml-system-design.md), which covers GenAI, RAG, and agentic systems first. Use this page when a role focuses on recommendation, ranking, ads, search, or perception.

Classic ML design rounds still follow the [12-step framework](./ml-system-design.md#2-the-12-step-framework). The difference is the emphasis: label definition, feature pipelines, multi-stage retrieval and ranking, calibration, and online experimentation. Use the [practice template](./mlsd-template.md) to structure your answer under time pressure.

## Case studies

| Case study | Core pattern | Key topics |
| --- | --- | --- |
| [Video recommendation](./mlsd-video-recom.md) | Candidate generation + ranking | Two-tower retrieval, multi-objective ranking, cold start |
| [People you may know](./mlsd-pymk.md) | Graph-based recommendation | Graph features, link prediction, GNNs |
| [Event recommendation](./mlsd-event-recom.md) | Short-lived, location-aware items | Learning to rank, location features, cold start |
| [Game recommendation](./mlsd-game-recom.md) | Personalized recommendation | Embeddings, engagement objectives |
| [News feed ranking](./mlsd-newsfeed.md) | Multi-task ranking | Engagement prediction, freshness, integrity |
| [Ads click prediction](./mlsd-ads-ranking.md) | Calibrated CTR prediction | Feature crosses, NCE, calibration, continual training |
| [Search ranking](./mlsd-search.md) | Retrieval + learning to rank | Lexical and embedding retrieval, nDCG, position bias |
| [Image search](./mlsd-image-search.md) | Embedding retrieval | Contrastive learning, ANN indexing |
| [Multimodal video search](./mlsd-mm-video-search.md) | Text-to-video retrieval | Text and video encoders, fusion |
| [Harmful content detection](./mlsd-harmful-content.md) | Multimodal, multi-task classification | Late vs. early fusion, label sources, cascades |
| [Autonomous-vehicle perception](./mlsd-av.md) | Real-time perception | Sensor fusion, object detection, safety |

## Building blocks

- [Feature engineering and preprocessing](./mlsd-feature-eng.md): tabular, text, image, and video features, plus training–serving consistency.
- [Modeling and retrieval building blocks](./mlsd-modeling-popular-archs.md): two-tower, wide and deep, DCN, multi-task models, object detectors, and ANN serving.
- [Metrics](./mlsd-metrics.md): ranking, classification, and online metrics.
- [ML systems at major companies](./ml-companies.md): engineering blog posts and papers for real-world references.
