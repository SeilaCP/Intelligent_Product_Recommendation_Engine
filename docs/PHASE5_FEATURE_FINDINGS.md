# Phase 5 Feature Engineering Findings

## Collaborative features

- 52,689 matched listening events were aggregated into 7,912 user-track interactions.
- All 47 users are represented.
- 3,166 unique Spotify tracks have mapped interactions.
- Play counts range from repeated listens to 5,786 log-strength on the upper end.
- Interaction strength uses `log1p(play_count)`.
- Ambiguous track mappings are excluded from collaborative feature construction.

## Content features

- The item matrix contains 3,166 tracks and 101 features.
- Nine numerical audio features are standardized:
  - danceability
  - energy
  - valence
  - acousticness
  - instrumentalness
  - speechiness
  - tempo
  - loudness
  - duration_ms
- 92 pipe-separated genre labels are converted into multi-hot genre columns.

## Generated outputs

- `interactions.csv`
- `user_mapping.csv`
- `track_indices.csv`
- `track_mapping_resolved.csv`
- `item_features.csv`
- `item_feature_matrix.npz`
- `item_feature_names.json`
- `phase5_feature_report.json`

The next phase should inspect feature distributions and correlations, then document the final feature selection without removing features based only on correlation.
