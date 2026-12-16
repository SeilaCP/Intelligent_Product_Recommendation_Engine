# Phase 6 Feature Analysis Findings

## Numerical features

All nine numerical audio features are retained for initial experiments:

- danceability
- energy
- valence
- acousticness
- instrumentalness
- speechiness
- tempo
- loudness
- duration_ms

Correlation analysis identifies three pairs with absolute correlation of at least 0.5:

| Feature A | Feature B | Correlation |
|---|---|---:|
| energy | loudness | 0.7422 |
| energy | acousticness | -0.6903 |
| acousticness | loudness | -0.5265 |

These correlations suggest redundancy, but the features describe related but meaningfully different aspects of sound. They will remain in the initial feature set and may be tested in later ablations.

## Genre features

All 92 observed genres represented in the mapped track catalog are retained as multi-hot features.

## Interactions

The interaction-strength distribution is right-skewed:

- Play count median: 2
- Play count maximum: 325
- `log1p(play_count)` median: 1.0986
- `log1p(play_count)` maximum: 5.7869

The log transformation is retained because it reduces extreme repeated-listen effects while preserving repeated listening as positive implicit feedback.

## Selection decision

Initial models should use all nine numerical features and all observed genre columns. Feature removal should be guided by downstream validation performance and ablation experiments, not correlation alone.
