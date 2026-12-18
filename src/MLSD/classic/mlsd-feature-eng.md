# Feature Engineering and Preprocessing

[← Back to Classic ML System Design](../classic-ml-system-design.md)

> Part of the [Classic ML System Design](../classic-ml-system-design.md) track. For LLM tokenization and embeddings, see [GenAI and LLM Fundamentals](../../genai/llm-fundamentals.md).

In a design interview, describe how each raw input becomes model-ready features, where that transformation runs (batch, streaming, or request time), and how you keep training and serving consistent.

## Tabular and categorical features

- **Numeric features.** Use standardization or min–max scaling for most models. Use log transforms for heavy-tailed counts, and bucketing when the relationship is non-monotonic. Tree models rarely need scaling.
- **Categorical features.** Use one-hot encoding for low-cardinality values. For high-cardinality IDs (users, items, ads), use learned embeddings or the hashing trick, and reserve an "unknown" bucket for unseen values.
- **Cross features.** Combine features (for example, `country × device`) when the model cannot learn the interaction easily. Wide-and-deep and DCN models learn such crosses automatically.
- **Counting and aggregate features.** Use windowed counts and rates, such as clicks in the last 7 days. Compute them with point-in-time correctness to avoid label leakage.
- **Missing values.** Impute with training-only statistics and add an "is missing" indicator when absence is informative.

## Text

The pipeline is **normalization → tokenization → token IDs → encoder**.

- **Normalization.** Lowercasing, Unicode normalization, and punctuation or whitespace cleanup.
- **Tokenization.** Word, subword (BPE, WordPiece, SentencePiece), or character level. Subword tokenization handles rare words without an enormous vocabulary.
- **Token IDs.** Map tokens to IDs with a lookup table, or with hashing when the vocabulary is unbounded.
- **Statistical encoders.** Bag-of-words counts and TF-IDF, where $\text{tf-idf}(t, d) = \text{tf}(t, d) \cdot \log\frac{N}{\text{df}(t)}$. They are cheap, interpretable, and strong lexical baselines.
- **Learned encoders.** Word2Vec (CBOW predicts a word from its context; skip-gram predicts the context from a word) gives one static vector per word. Transformer encoders such as BERT or modern embedding models give contextual vectors, so the same word gets different embeddings in different sentences.

## Images

Decode → resize or crop → normalize per channel → augment (training only). Encode with a pretrained CNN (ResNet, EfficientNet) or a vision transformer (ViT, CLIP, SigLIP, DINOv2). A ViT splits the image into fixed-size patches, embeds each patch, and processes the patch sequence with self-attention.

## Video

Decode frames → sample frames (uniform or keyframes) → resize → normalize.

- **Frame-level encoding.** Encode sampled frames with an image model, then pool or attend over frame embeddings. This is cheaper to train and serve.
- **Video-level encoding.** Use 3D convolutions or video transformers (for example, ViViT) over the whole clip. This captures motion and temporal context better but costs more.
- **Audio and transcripts.** Use ASR transcripts and audio embeddings as extra signals for search and moderation.

## Training–serving consistency

- Define each feature once and reuse the same code or feature store for training and serving.
- Log the features used at serving time so future training data matches what the model actually saw.
- Monitor feature distributions for drift, missing-value spikes, and schema changes.
