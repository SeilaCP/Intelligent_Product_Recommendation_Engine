# Popularity Baseline Findings

## Model

The popularity baseline ranks tracks using training interactions only. It implements two ranking strategies:

1. Total play count
2. Number of unique listeners

Training tracks already consumed by a user are excluded from that user's recommendations.

## Validation results

| Ranking | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | Coverage | Diversity |
|---|---:|---:|---:|---:|---:|---:|
| Play count | 0.024444 | 0.013025 | 0.026471 | 0.009014 | 0.006001 | 0.868922 |
| Unique listeners | 0.033333 | 0.016599 | 0.037107 | 0.013194 | 0.009160 | 0.857177 |

The unique-listener ranking outperforms the play-count ranking on ranking metrics and catalog coverage for this corrected validation split. The play-count ranking has slightly higher genre diversity.

The metrics cover 45 users because some users have no eligible new-to-user, training-catalog relevance after chronological event-level evaluation filtering.

## Interpretation

The chronological split is now performed on mapped listening events before aggregation. Evaluation relevance includes only tracks that are new to a user and present in the training-observed collaborative catalog. These are baseline results only. The popularity model does not learn personalized preferences. Low catalog coverage is expected because only a small set of globally popular tracks is recommended repeatedly.
