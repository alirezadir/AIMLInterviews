# Image Search (Visual Search)

[← Back to Classic ML System Design](../classic-ml-system-design.md)

> Given a query image, return visually similar images, as in Pinterest visual search. **Core pattern:** contrastive representation learning plus approximate nearest-neighbor retrieval.

## 1. Problem Formulation
* Clarifying questions
    - What is the primary (business) objective of the visual search system?
    - What are the specific use cases and scenarios where it will be applied?
    - What are the system requirements (such as response time, accuracy, scalability, and integration with existing systems or platforms)?
    - How will users interact with the system? (click, like, share, etc)? Click only
    - What types of visual content will the system search through (images, videos, etc.)? Images only 
    - Are there any specific industries or domains where this system will be deployed (e.g., fashion, e-commerce, art, industrial inspection)?
    - What is the expected scale of the system in terms of data and user interactions?
    - Personalized? not required 
    - Can we use metadata? In general yes, here let's not. 
    - Can we assume the platform provides images which are safe? Yes
* Use case(s) and business goal
  * Use case: allowing users to search for visually similar items, given a query image by the user 
  * business goal: enhance user experience, increase click through rate, conversion rates, etc (depends on use case)
* Requirements
  * response time, accuracy, scalability (billions of images)
* Constraints
  * budget limitations, hardware limitations, or legal and privacy constraints
* Data: sources and availability
  * sources of visual data: user-generated, product catalogs, or public image databases?
  * Available? 
* Assumptions
* ML formulation: 
  * ML Objective: retrieve images that are similar to query image in terms of visual content 
  * ML I/O: I: a query image, and O: a ranked list of most similar images to the query image 
  * ML category: Ranking problem (rank a collection of items based on their relevance to a query)

## 2. Metrics
* Offline metrics 
  * MRR 
  * Recall@k 
  * Precision@k 
  * mAP 
  * nDCG 
* Online metrics 
  * CTR 
  * Time spent on images 

## 3. Architectural Components
* High level architecture 
  * Representation learning: 
    * transform input data into representations (embeddings) - similar images are close in their embedding space 
    * use distance between embeddings as a similarity measure between images 

## 4. Data Collection and Preparation
* Data Sources
  * User profile
  * Images 
    * image file
    * metadata
  *  User-image interactions: impressions, clicks: 
  * Context 
* Data storage
* ML Data types
* Labelling

## 5. Feature Engineering
* Feature selection 
  * User profile : User_id, username, age, gender, location (city, country), lang, timezone
  * Image metadata: ID, user ID, tags, upload date, ... 
  * User-image interactions: impressions, clicks: 
    * user id, Query img id, returned img id, interaction type (click, impression), time, location
* Feature representation 
  * Representation learning (embedding)
* Feature preprocessing 
  * common feature preprocessing for images: 
    * Resize (e.g. 224x224), Scale (0-1), normalize (mean 0, var 1), color mode (RGB, CMYK) 

## 6. Model Development and Offline Evaluation
* Model selection 
  * we choose NN because of 
    * unstructured data (images, text) -> NN good at it 
    * embeddings needed 
  * Architecture type: 
    * CNN based e.g. ResNet 
    * Transformer based (ViT)
    * Example: Image -> Convolutional layers -> FC layers -> embedding vector  
* Model Training 
  * contrastive learning -> used for image representation learning 
    * train to distinguish similar and dissimilar items (images)
* Dataset 
  * each data point: query img, positive sample (similar to q), n - 1 neg samples (dissimilar)
    * query img : randomly choose 
    * neg samples: randomly choose 
    * positive samples: human judge, interactions (e.g. click) as a proxy, artificial image generated from q (self supervision)
      * human: expensive, time consuming 
      * interactions: noisy and sparse 
      * artificial: augment (e.g. rotate) and use as a positive sample (similar to simCLR or MoCo) - data distribution differs in reality 
* Loss Function: contrastive loss 
  * contrastive loss: 
    * works on pairs (Eq, Ei)
    * calculate distance: b/w pairs -> softmax -> cross entropy <- Labels 
* Model eval and HP tuning 
* Iterations 
  
## 7. Prediction Service
* Prediction pipeline 

  * Embedding generation service 
    * image -> preprocess -> embedding gen (ML model) -> img embedding 
  * NN search service 
    * retrieve the most similar images from embedding space 
      * Exact: O(N.D)
      * Approximate(ANN) - sublinear e.g. O(D.logN)
        * Tree based ANN (e.g. R-trees, Kd-trees) 
          * partition space into two (or more) at each non-leaf node, 
          * only search the partition for query q 
        * Locality Sensitive Hashing LSH 
          * using hash functions to group points into buckets (close points into same buckets)
        * Clustering based 
    * We use ANN using an existing library like Faiss (Facebook)
  * Re-ranking service 
    * business level logic and policies (e.g. filter inappropriate or private items, deduplicate, etc)
* Indexing pipeline
  * Indexing service: indexes images by their embeddings 
  * keep the table updated for new images 
  * increases memory usage -> use optimization (vector / product quantization)

## 8. Online Testing and Deployment
* Validate offline first, then run shadow traffic to compare predictions with the current system without affecting users.
* Run an A/B test with a pre-registered primary metric and guardrail metrics, and ramp traffic gradually (for example, 1% → 10% → 50%).
* Keep the previous model deployable for instant rollback.
* Primary metric: engagement with search results (for example, saves or clicks per query). Guardrail: query latency.

## 9. Scaling, Monitoring, and Updates
* Shard the ANN index across machines and replicate shards for query throughput.
* Embedding new images is a streaming job. Re-embedding the whole corpus after a model update is expensive, so plan for a backfill and a short period of dual indexes.
* Monitor recall@k against exact search on a sampled set, query latency, and index freshness.
* Retrain the embedding model periodically on new engagement data.

## 10. Other topics
* Text queries over images can reuse the same index with a joint text–image model such as CLIP.
* Deduplicate near-identical images before indexing and in the results.
* Filter unsafe or private images at indexing time as well as at re-ranking time.

## 11. 2026 update

- **Pretrained vision-language embeddings.** CLIP- and SigLIP-style encoders are the usual starting point; fine-tune them contrastively on your own engagement data.
- **One index for text and image queries.** A shared image-text embedding space lets the same index serve both "search by photo" and "search by words".
- **Vector databases as standard infrastructure.** Managed ANN services with filtering and hybrid search replace much custom indexing work.

## 12. Follow-up questions

- How do you build positive pairs for contrastive training when you have no labels?
- How do you keep the index fresh when millions of images are uploaded each day?
- How would you combine visual similarity with personalization?
- How do you filter near-duplicates out of the results?
