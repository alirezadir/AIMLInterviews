# ML Systems at Major Companies

[← Back to Classic ML System Design](../classic-ml-system-design.md)

Engineering posts, talks and papers that show how large companies build ranking, recommendation, search and ML platforms. Use them to ground interview answers in real designs. Older entries describe architectures that have since evolved; pair them with the recent work at the top.

## Recent work (2022–2025)

| Company | Topic | Year |
| --- | --- | --- |
| Netflix | [Foundation model for personalized recommendation](https://netflixtechblog.com/foundation-model-for-personalized-recommendation-1a0bd8e02d39) | 2025 |
| Meta | [Actions Speak Louder than Words: generative recommenders (HSTU)](https://arxiv.org/abs/2402.17152) | 2024 |
| LinkedIn | [LiGNN: graph neural networks at LinkedIn](https://arxiv.org/abs/2402.11139) | 2024 |
| Google | [Recommender systems with generative retrieval (TIGER, semantic IDs)](https://arxiv.org/abs/2305.05065) | 2023 |
| Pinterest | [PinnerFormer: sequence modeling for user representation](https://arxiv.org/abs/2205.04507) | 2022 |

## Classic references by company

### Meta

| Topic |
| --- |
| [Machine Learning at Facebook Talk](https://www.youtube.com/watch?v=C4N1IZ1oZGw) |
| [Scaling AI Experiences at Facebook with PyTorch](https://www.youtube.com/watch?v=O8t9xbAajbY) |
| [Understanding text in images and videos](https://ai.facebook.com/blog/rosetta-understanding-text-in-images-and-videos-with-machine-learning/) |
| [Protecting people](https://ai.facebook.com/blog/advances-in-content-understanding-self-supervision-to-protect-people/) |
| [Practical Lessons from Predicting Clicks on Ads at Facebook](https://quinonero.net/Publications/predicting-clicks-facebook.pdf) |
| [How Facebook News Feed Works](https://techcrunch.com/2016/09/06/ultimate-guide-to-the-news-feed/) |
| [ML and Auction Theory](https://www.youtube.com/watch?v=94s0yYECeR8) |
| [Serving Billions of Personalized News Feeds with AI - Meihong Wang](https://www.youtube.com/watch?v=wcVJZwO_py0&t=80s) |
| [Generating a Billion Personal News Feeds](https://www.youtube.com/watch?v=iXKR3HE-m8c&list=PLefpqz4O1tblTNAtKaSIOU8ecE6BATzdG&index=2) |
| [Instagram feed ranking](https://www.facebook.com/atscaleevents/videos/1856120757994353/?v=1856120757994353) |
| [How Instagram Feed Works](https://techcrunch.com/2018/06/01/how-instagram-feed-works/) |
| [Photo search](https://engineering.fb.com/ml-applications/under-the-hood-photo-search/) |
| [Instagram explore recommendation](https://about.instagram.com/blog/engineering/designing-a-constrained-exploration-system) |
| [Recommending items to more than a billion people](https://engineering.fb.com/core-data/recommending-items-to-more-than-a-billion-people/) |
| [Social recommendations](https://engineering.fb.com/android/made-in-ny-the-engineering-behind-social-recommendations/) |
| [Live videos](https://engineering.fb.com/ios/under-the-hood-broadcasting-live-video-to-millions/) |
| [Large Scale Graph Partitioning](https://engineering.fb.com/core-data/large-scale-graph-partitioning-with-apache-giraph/) |
| [TAO: Facebook’s Distributed Data Store for the Social Graph](https://www.youtube.com/watch?time_continue=66&v=sNIvHttFjdI&feature=emb_logo) |
| [TAO (paper)](https://www.usenix.org/system/files/conference/atc13/atc13-bronson.pdf) |
| [NLP at Facebook](https://www.youtube.com/watch?v=ZcMvffdkSTE) |

### Google

| Topic |
| --- |
| [The YouTube Video Recommendation System](https://www.inf.unibz.it/~ricci/ISR/papers/p293-davidson.pdf) |
| [Deep Neural Networks for YouTube Recommendations](https://storage.googleapis.com/pub-tools-public-publication-data/pdf/45530.pdf) |
| [Recommending What Video to Watch Next: A Multitask Ranking System](https://daiwk.github.io/assets/youtube-multitask.pdf) |
| [Exploring Transfer Learning with T5](https://ai.googleblog.com/2020/02/exploring-transfer-learning-with-t5.html) |
| [Google Research, 2022 & beyond](https://ai.googleblog.com/2023/01/google-research-2022-beyond-language.html) |
| [How Google Search works](https://www.google.com/search/howsearchworks/) |
| [PageRank: an introduction](https://www.youtube.com/watch?v=IKXvSKaI2Ko) |
| [PageRank: the algorithm that started Google](https://www.youtube.com/watch?v=qxEkY8OScYY) |
| [TFX workshop by Robert Crowe](https://conferences.oreilly.com/artificial-intelligence/ai-ca-2019/cdn.oreillystatic.com/en/assets/1/event/298/TFX_%20Production%20ML%20pipelines%20with%20TensorFlow%20Presentation.pdf) |
| [Google Cloud Platform Big Data and Machine Learning Fundamentals](https://www.coursera.org/learn/gcp-big-data-ml-fundamentals) |

### LinkedIn

| Topic |
| --- |
| [Learning to be Relevant](http://www.shivanirao.info/uploads/3/1/2/8/31287481/cikm-cameryready.v1.pdf) |
| [Two tower models for retrieval](https://www.linkedin.com/pulse/personalized-recommendations-iv-two-tower-models-gaurav-chakravorty/) |
| [A closer look at the AI behind course recommendations on LinkedIn Learning (Part 1)](https://engineering.linkedin.com/blog/2020/course-recommendations-ai-part-one) |
| [A closer look at the AI behind course recommendations on LinkedIn Learning (Part 2)](https://engineering.linkedin.com/blog/2020/course-recommendations-ai-part-two) |
| [Intro to AI at Linkedin](https://engineering.linkedin.com/blog/2018/10/an-introduction-to-ai-at-linkedin) |
| [Building The LinkedIn Knowledge Graph](https://engineering.linkedin.com/blog/2016/10/building-the-linkedin-knowledge-graph) |
| [The AI Behind LinkedIn Recruiter search and recommendation systems](https://engineering.linkedin.com/blog/2019/04/ai-behind-linkedin-recruiter-search-and-recommendation-systems) |
| [Communities AI: Building communities around interests on LinkedIn](https://engineering.linkedin.com/blog/2019/06/building-communities-around-interests) |
| [Linkedin's follow feed](https://engineering.linkedin.com/blog/2016/03/followfeed--linkedin-s-feed-made-faster-and-smarter) |

### Netflix

| Topic |
| --- |
| [Recommendation at Netflix](https://www.slideshare.net/moustaki/recommending-for-the-world) |
| [Past, Present & Future of Recommender Systems: An Industry Perspective](https://www.slideshare.net/justinbasilico/past-present-future-of-recommender-systems-an-industry-perspective) |
| [Deep learning for recommender systems](https://www.slideshare.net/moustaki/deep-learning-for-recommender-systems-86752234) |
| [Reliable ML at Netflix](https://www.slideshare.net/justinbasilico/making-netflix-machine-learning-algorithms-reliable) |
| [ML at Netflix (Spark and GraphX)](https://www.slideshare.net/SessionsEvents/ehtsham-elahi-senior-research-engineer-personalization-science-and-engineering-group-at-netflix-at-mlconf-sea-50115?next_slideshow=1) |
| [Recent Trends in Personalization](https://www.slideshare.net/justinbasilico/recent-trends-in-personalization-a-netflix-perspective) |
| [Artwork Personalization @ Netflix](https://www.slideshare.net/justinbasilico/artwork-personalization-at-netflix) |

### Airbnb

| Topic |
| --- |
| [Categorizing Listing Photos at Airbnb](https://medium.com/airbnb-engineering/categorizing-listing-photos-at-airbnb-f9483f3ab7e3) |
| [WIDeText: A Multimodal Deep Learning Framework](https://medium.com/airbnb-engineering/widetext-a-multimodal-deep-learning-framework-31ce2565880c) |
| [Applying Deep Learning To Airbnb Search](https://dl.acm.org/doi/pdf/10.1145/3292500.3330658) |

### Uber

| Topic |
| --- |
| [DeepETA: How Uber Predicts Arrival Times Using Deep Learning](https://www.uber.com/blog/deepeta-how-uber-predicts-arrival-times/) |

### AWS

| Topic |
| --- |
| [AWS Machine Learning Blog](https://aws.amazon.com/blogs/machine-learning/) |
| [Deploy a machine learning model with AWS Elastic Beanstalk](https://medium.com/swlh/deploy-a-machine-learning-model-with-aws-elasticbeanstalk-dfcc47b6043e) |
| [Deploying Machine Learning Models as API using AWS](https://medium.com/towards-artificial-intelligence/deploying-machine-learning-models-as-api-using-aws-a25d05518084) |
| [Serverless Machine Learning On AWS Lambda](https://medium.com/swlh/how-to-deploy-your-scikit-learn-model-to-aws-44aabb0efcb4) |
