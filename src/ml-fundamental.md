# <a name="breadth"></a> Classic ML Fundamentals (Breadth)

[← Back to all modules](../README.md#interview-modules)

> **Classic ML track.** For AI engineering roles, start with [GenAI, LLM, and Agentic AI Fundamentals](./genai/llm-fundamentals.md). Use this page when a role still covers general ML breadth, such as applied science, ranking and recommendation, or data science.

A breadth interview checks your general ML knowledge from both theoretical and practical angles. Unlike depth interviews, breadth rounds follow a similar structure across interviewers. Aim to define each concept clearly, state when you would use it, and name its main failure mode.

## 1. Review material

Courses, if you need to rebuild foundations:

- [Andrew Ng's Machine Learning Specialization](https://www.coursera.org/specializations/machine-learning-introduction)
- [Deep Learning Specialization](https://www.coursera.org/specializations/deep-learning)
- [Structuring Machine Learning Projects](https://www.coursera.org/learn/machine-learning-projects)

Quick review, if you already know the concepts:

- [StatQuest machine learning videos](https://www.youtube.com/watch?v=Gv9_4yMHFhI&list=PLblh5JKOoLUICTaGLRoHQDuF_7q2GfuJF) and [StatQuest statistics](https://www.youtube.com/watch?v=qBigTkBLU6g&list=PLblh5JKOoLUK0FLuzwntyYI10UQFUhsY9)
- [Machine learning cheatsheet](https://ml-cheatsheet.readthedocs.io/en/latest/)
- [Chris Albon's ML flashcards](https://machinelearningflashcards.com/)

## 2. Topics

### Learning paradigms

- Supervised, unsupervised, semi-supervised, and self-supervised learning, with an example of each.
- Classification, regression, and clustering problems.
- Parametric vs. non-parametric models, and linear vs. non-linear models.

### Supervised learning

- **Linear regression.** Least squares, residuals, and the assumptions behind them.
- **Logistic regression.** The sigmoid, the cross-entropy loss, and how to implement both.
- **Support vector machines.** Margins, hinge loss, and the kernel trick.
- **Linear discriminant analysis (LDA).** A linear classifier that also works as supervised dimensionality reduction.
- **Decision trees.** Split criteria (Gini, entropy), stopping conditions, pruning, and inference.
- **Ensembles.** Bagging vs. boosting. Random forests, AdaBoost, gradient boosting, and XGBoost/LightGBM. Be ready to compare them on bias, variance, and training cost.
- **Optimization.** Gradient descent and its variants: SGD, momentum, RMSProp, Adam, and AdamW.
- **Loss functions.** Squared error, logistic loss, cross-entropy (know the formula), and hinge loss.

### Model evaluation and selection

- **Classification metrics.** The confusion matrix, accuracy, precision, recall, specificity, and F1. Know how to choose among them for imbalanced data.
- **Threshold metrics.** The ROC curve, AUC, and precision–recall curves. Prefer PR curves when positives are rare.
- **Multiclass metrics.** Micro, macro, and weighted averaging.
- **Model selection.** Train/validation/test splits, k-fold cross-validation (k = 5 or 10 is typical), and leakage-safe splits for time series.

### Unsupervised learning

- **Clustering.** k-means (centroid), hierarchical clustering (connectivity), DBSCAN (density), and Gaussian mixture models.
- **Dimensionality reduction.** PCA, ICA, t-SNE, and UMAP. PCA is for compression and preprocessing; t-SNE and UMAP are mainly for visualization.
- **Sequence models.** Hidden Markov models, Markov processes, transition and emission probabilities, and the Viterbi algorithm (advanced).
- **Topic models.** Latent semantic analysis (SVD on a term–document matrix).

### Generalization and data

- **Bias–variance trade-off.** Recognize underfitting and overfitting from learning curves.
- **Regularization.** L1 (Lasso) for sparsity, L2 (Ridge) for shrinkage, plus dropout, early stopping, and data augmentation.
- **Sampling.** Uniform, stratified, weighted, and reservoir sampling.
- **Data issues.** Missing data, class imbalance, outliers, and distribution shift between training and serving.
- **Feature engineering.** Scaling, encoding categorical features, feature selection, and feature importance.
- **Similarity metrics.** Euclidean, Manhattan, cosine, and Mahalanobis distance.

### Deep learning

- **Feedforward networks.** Activations, initialization, and backpropagation. For example, use sigmoid outputs for labels that are not mutually exclusive.
- **Normalization.** Batch normalization vs. layer normalization, and why transformers use layer norms.
- **CNNs.** Convolution, pooling, receptive fields, and transfer learning from pretrained backbones.
- **RNNs and LSTMs.** Backpropagation through time, vanishing and exploding gradients, and how gating helps. Know how to apply dropout to an LSTM (between layers, or the same mask across time steps).
- **Seq2seq and attention.** Encoder–decoder RNNs, and why attention replaced the fixed context vector.
- **Dropout.** What it does at training vs. inference time.
- **Attention and transformers.** Covered in depth in [GenAI and LLM Fundamentals](./genai/llm-fundamentals.md#1-transformer-and-llm-internals).
- **Embeddings.** Word embeddings and learned entity embeddings for recommendation.

### Statistics and probability

- Maximum likelihood (MLE) and maximum a posteriori (MAP) estimation.
- Naive Bayes and the conditional independence assumption.
- Hypothesis tests, p-values, confidence intervals, and statistical power, especially for A/B testing.
- R-squared and its limits.

### Computational cost

Know the training and inference complexity of common models. For example, kNN inference is O(nd) per query without an index, and exact attention is O(T²d) in sequence length T.

## 3. Sample questions

- How does machine learning differ from traditional programming?
- What is the difference between supervised, unsupervised, and semi-supervised learning?
- What are the main stages of building and deploying an ML model?
- Explain the bias–variance trade-off. How do you detect and fix overfitting?
- Why split data into train, validation, and test sets? When is random splitting wrong?
- Explain L1 and L2 regularization and their effect on weights.
- How do you handle missing or corrupted data?
- How does a decision tree choose a split? How do random forests and gradient-boosted trees differ?
- Explain logistic regression and derive its gradient.
- Compare k-means and k-nearest neighbors.
- Explain SVMs and the kernel trick.
- Explain gradient descent and the differences between SGD, momentum, and Adam.
- Explain backpropagation.
- How does a CNN work, and what is transfer learning?
- Which metric would you use for a fraud model with 0.1% positives, and why?
- What is deep learning, and how does it differ from traditional machine learning?
- More practice: [45 ML interview questions (Simplilearn)](https://www.simplilearn.com/tutorials/machine-learning-tutorial/machine-learning-interview-questions).
