# Two-tower video recommender on KuaiRec

**Result:** with logQ correction, the two-tower model has 24% higher recall@50 than recommending popular videos (without it, it does worse). Re-ranking raises recall from 0.193 to 0.244, though sorting by shortest video does slightly better (0.251).

Picks 50 videos a user is likely to like, using real watch logs from the Kuaishou short-video app.

## How it works

- **Liked:** total watch time on a video is at least 2 times its length. The KuaiRec paper uses "more than 2 times"; this project uses "2 times or more".
- **User tower:** user ID → 64 numbers.
- **Video tower:** video ID and category tags → 64 numbers.
- **Score:** dot product of the two normalized vectors.
- **Training:** in-batch softmax with batches of 4,096 liked pairs, for 30 epochs.
- **logQ correction:** adjusts for popular videos appearing more often as in-batch negatives.
- **Epoch choice:** best validation NDCG, using 5% of the training pairs.

## Results (top 50)

| Method | Recall | Precision | NDCG | MRR |
|---|---|---|---|---|
| Popular videos | 0.1556 | 0.2467 | 0.2662 | 0.4238 |
| Two-tower, no logQ (epoch 10) | 0.1485 | 0.2215 | 0.2319 | 0.2918 |
| **Two-tower with logQ (epoch 30)** | **0.1934** | **0.2508** | **0.3232** | **0.6074** |

- With logQ, recall is about 24% higher than the popular baseline and NDCG about 21% higher.
- Precision is about the same as the baseline.
- Without logQ, the model does worse than the baseline on all four metrics.

## Second step: re-ranking the top 200

The two-tower model picks 200 videos, then they are re-ordered and the top 50 kept.

| Order of the 200 | Recall | Precision | NDCG | MRR |
|---|---|---|---|---|
| Two-tower score | 0.1934 | 0.2508 | 0.3232 | 0.6074 |
| Ranking model | 0.2441 | 0.3475 | 0.4463 | 0.7590 |
| Shortest video first | **0.2510** | **0.3604** | **0.4815** | **0.8319** |

- The ranking model (gradient boosting on two-tower score, video length, video like rate, video watch count and user like rate) raises recall by about 26% over the two-tower order.
- Simply sorting by length does even better than the ranking model. "Liked" means watching at least 2 times the length, which favors short videos.
- Stage 1 finds 30.9% of liked videos in its 200, which caps the recall of any re-ranking.

## Video vectors

![Video vectors in 2D](videos.png)

t-SNE view of the learned video vectors, colored by category.

Category 28 forms visible groups and category 8 sits mostly on one side. Most other categories are mixed, so the clustering by category is weak.

## Limitations

- One random seed.
- Validation NDCG was still rising slightly at epoch 30.

## How to run

1. Download [KuaiRec](https://github.com/chongminggao/KuaiRec) and unzip it into `data/`.
2. Install: `pip install torch numpy pandas scikit-learn matplotlib`
3. Run:

```
python prepare.py
python train.py
python train.py --no-logq
python rerank.py
python plot.py
```

## References

- [KuaiRec paper](https://arxiv.org/abs/2202.10842). Dataset license: CC BY-SA 4.0.
- [Scaling the Instagram Explore recommendations system](https://engineering.fb.com/2023/08/09/ml-applications/scaling-instagram-explore-recommendations-system/)
- [Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/)
- [TensorFlow Recommenders: basic retrieval](https://www.tensorflow.org/recommenders/examples/basic_retrieval)
- [TorchRec retrieval example](https://github.com/pytorch/torchrec/tree/main/examples/retrieval)
