# Hybrid Music Recommendation System — Technical Report

**Status:** Data pipeline through Phase 7 and the popularity baseline have been implemented. Implicit ALS, content-based KNN, LightFM + WARP, final model comparison, and Streamlit UI are not yet implemented.

## 1. Executive summary

This project prepares Last.fm listening history and Spotify track metadata for a hybrid music recommendation study. It profiles and cleans both datasets, matches Last.fm track identifiers to Spotify catalog tracks, builds collaborative and content features, analyzes those features, creates chronological train/validation/test data, and evaluates two global popularity ranking baselines.

The current usable mapped dataset contains 52,689 Last.fm listening events mapped to 3,166 Spotify tracks across 47 users. The popularity baseline was evaluated on 45 users with eligible validation relevance. The unique-listener strategy outperformed total-play-count ranking on Precision@10, Recall@10, NDCG@10, and MAP@10 in this validation run. These figures are preliminary and apply only to the constructed data and evaluation protocol.

## 2. Research objective

The intended research question is:

> Does combining user listening behavior with Spotify audio features improve recommendation quality compared with collaborative-only and content-only approaches?

Planned model comparison:

1. Popularity-based baseline
2. Implicit ALS collaborative filtering
3. Content-based KNN
4. LightFM + WARP hybrid model

Only the popularity baseline has currently produced recommendation evaluation results. No conclusion about hybrid-model superiority can yet be drawn.

## 3. Input data

The pipeline uses existing local CSV snapshots; it does not download data or modify these source files.

### 3.1 Last.fm listening history

Input: `data/spotify/clean_lastfm.csv`

- 914,887 rows and 11 columns in the source snapshot.
- Fields include `user_id`, `timestamp`, artist/track names, MusicBrainz IDs, and user demographic fields.
- 47 unique users, 14,949 artist names, 101,415 track names, and 120,619 distinct MusicBrainz track IDs.
- Timestamp span: 2005-02-14 11:21:05 through 2009-06-19 16:41:48.
- Initial profiling found no null values, exact duplicate events, or invalid timestamps.

The filename includes “clean”, but it is treated as an input snapshot. The Phase 3 cleaner writes separate derived data under `data/processed/`.

### 3.2 Spotify track metadata

Input: `data/spotify/clean_track.csv`

- 113,999 rows and 20 columns in the source snapshot.
- 89,740 distinct Spotify track IDs and 114 genre labels.
- Initial profiling found no null values.
- There are 450 exact duplicate rows and 24,259 rows beyond the unique track-ID count. Multiple rows for one Spotify ID represent genre assignments in the source and are consolidated while retaining all observed genres.
- Fields include artist, album, title, popularity, duration, explicit flag, audio features, and genre.

### 3.3 Local environment

Python package requirements are listed in [requirements.txt](../requirements.txt). Commands below assume the project virtual environment on Windows:

```powershell
.\.venv\Scripts\python.exe -m <module>
```

## 4. Data and modeling workflow

### Phase 1–2: Understanding and EDA

The pipeline reports shapes, columns, data types, missing values, cardinalities, sample values, activity distributions, top artists/tracks, long-tail listening activity, genre counts, numerical distributions, and correlations. It writes a data dictionary and plots. The main sources are `src/data/profiling.py` and `src/eda/phase1_phase2.py`.

### Phase 3: Cleaning

Cleaning is non-destructive: source CSVs remain unchanged and cleaned derivatives are written to `data/processed/`.

- Last.fm timestamps are parsed, required fields are checked, exact duplicate rows are removed if present, and normalized name keys are added.
- Repeated events with distinct timestamps are retained.
- Spotify rows are checked for required fields and numeric bounds. Exact duplicate rows are removed. Rows sharing a Spotify ID are consolidated to one track with pipe-separated genre labels.

Observed result: all 914,887 Last.fm rows were retained; Spotify was reduced to 89,740 unique tracks after duplicate-row removal and track-ID aggregation.

### Phase 4: Track integration

Last.fm artist and track text is normalized (Unicode normalization, diacritic removal, lowercasing, punctuation-to-space) and matched against normalized Spotify artist/title pairs. Exact key matches are preferred; fuzzy matching is attempted for unmatched pairs, constrained first to an artist candidate. Candidate matches and ambiguity flags are written to a reusable mapping file.

The phase 4 report records 117,669 Last.fm unique artist/title pairs, 3,688 exact pair matches, 196 fuzzy pair matches, 567 ambiguous pairs, and 64,193 matched events (7.0165% of the Last.fm events used by that report). This is the broad candidate-match coverage. The persisted mapping has multiple rows for some Last.fm tracks where multiple Spotify candidates exist. Phase 5 excludes ambiguous rows and resolves to unique MusicBrainz-ID matches before feature creation, resulting in 52,689 events for the model-ready pipeline (about 5.76% of source events).

### Phase 5: Feature engineering

Collaborative events are aggregated by user and Spotify track:

- `play_count` = number of mapped Last.fm events
- `interaction_strength` = `log1p(play_count)`
- first and last interaction timestamps are retained

The item feature matrix combines nine standardized numeric audio features with 92 multi-hot genre features, yielding 3,166 items × 101 features. The nine numeric features are danceability, energy, valence, acousticness, instrumentalness, speechiness, tempo, loudness, and duration.

Resolved mappings yield 52,689 mapped events, 7,912 user-track rows before the corrected split, 47 users, and 3,166 mapped tracks.

### Phase 6: Feature analysis

All nine audio features and all 92 genres were retained for initial model experiments. The largest observed absolute correlations are energy/loudness (0.7422), energy/acousticness (-0.6903), and acousticness/loudness (-0.5265). Correlation alone was not used to remove features.

The play-count median is 2 and maximum is 325. `log1p(play_count)` is used to dampen the influence of highly repeated tracks without treating missing interactions as negative feedback.

### Phase 7: Data preparation

The corrected splitter processes mapped raw listening events in timestamp order per user, divides events into nominal 70% train, 15% validation, and 15% test windows, and only then aggregates each split into user-track interactions.

Observed counts:

| Quantity | Count |
|---|---:|
| Mapped raw events | 52,689 |
| Training events | 36,933 |
| Validation events | 7,878 |
| Test events | 7,878 |
| Aggregated training interactions | 6,195 |
| Aggregated validation interactions | 2,638 |
| Aggregated test interactions | 2,414 |
| Eligible validation labels | 735 |
| Eligible test labels | 779 |

Validation/test relevance is limited to items that are new to that user after their training history and are present in the training-observed collaborative catalog. Cold-start items are reported separately. There were zero chronological boundary violations. Repeated user-track pairs can occur in different event splits because users may replay tracks; repeats already observed in a user's training history are not counted as new-item relevance.

The training user-item matrix is 47 × 3,166 with 6,195 non-zero values. The candidate catalog and mappings are persisted for consistent indexing.

### Popularity baseline

The baseline fits from training interactions only. It produces rankings by (1) total training play count and (2) unique training listeners. Recommendations exclude each user's training tracks. Validation uses the eligible new-to-user labels above.

| Strategy | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | Catalog coverage | Genre diversity |
|---|---:|---:|---:|---:|---:|---:|
| Total play count | 0.024444 | 0.013025 | 0.026471 | 0.009014 | 0.006001 | 0.868922 |
| Unique listeners | 0.033333 | 0.016599 | 0.037107 | 0.013194 | 0.009160 | 0.857177 |

The reported means cover 45 users with eligible validation labels. Precision@10 uses a fixed denominator of 10; recall@10 is the fraction of a user's eligible validation tracks found in the top 10. Catalog coverage is the union of recommended track IDs divided by the 3,166-item catalog. Genre diversity is mean pairwise Jaccard distance between recommended tracks' genre sets.

The popularity recommender ranks only tracks observed in the training interactions: 2,780 tracks in the corrected Phase 7 training split. The score is a baseline result, not a measure of model quality for the broader full Spotify catalog. Across users, the unique-listener recommendations contained 29 distinct tracks and the play-count recommendations contained 19 distinct tracks.

## 5. Function and data contract overview

Detailed signatures, inputs, returns, file writes, and invocation examples are in the [Function Reference](./FUNCTION_REFERENCE.md).

Core data contracts:

| Artifact | Shape / grain | Key fields |
|---|---|---|
| `clean_lastfm.csv` | one Last.fm event per row | `user_id`, `timestamp`, `musicbrainz_track_id` |
| `clean_track.csv` | one Spotify track per row after cleaning | `track_id`, `track_genre`, audio features |
| `track_mapping.csv` | one or more candidates per Last.fm track | MusicBrainz ID, Spotify ID, confidence, ambiguity |
| `interactions.csv` | one row per user-Spotify track before split | `user_id`, `spotify_track_id`, `play_count`, `interaction_strength` |
| `item_feature_matrix.npz` | 3,166 × 101 sparse CSR | row order keyed by track index |
| split interaction files | one row per user-track in each split | IDs, counts, timestamps |
| `train_user_item_matrix.npz` | 47 × 3,166 sparse CSR | values are `log1p(play_count)` |

## 6. Reproducible commands

```powershell
.\.venv\Scripts\python.exe -m src.eda.phase1_phase2
.\.venv\Scripts\python.exe -m src.data.cleaning
.\.venv\Scripts\python.exe -m src.data.integration
.\.venv\Scripts\python.exe -m src.features.engineering
.\.venv\Scripts\python.exe -m src.features.analysis
.\.venv\Scripts\python.exe -m src.data.preparation
.\.venv\Scripts\python.exe -m src.evaluation.evaluate_popularity
```

Run in this order because downstream phases read artifacts created by earlier phases. Phase 7 expects `track_mapping_resolved.csv`, `user_mapping.csv`, `track_indices.csv`, and `item_feature_matrix.npz` generated by Phase 5.

## 7. Limitations and risks

1. **Low mapping coverage:** only 52,689 mapped events (about 5.76% of 914,887 source events) are used by the resolved mapping in the current prepared pipeline. Coverage limits the evidence available to every model.
2. **Small user population:** 47 users is a small base for generalizing collaborative filtering metrics.
3. **Ambiguous matches:** phase 4 preserves ambiguity; phase 5 excludes ambiguous mappings. Manual match review or stronger ID-based integration could increase coverage.
4. **Cold start:** collaborative evaluation excludes held-out items not observed in training, and reports them separately. Content and hybrid systems should be evaluated on a separately defined cold-start task.
5. **Feature transformation leakage risk:** `StandardScaler` is currently fitted over the full mapped item catalog during Phase 5, before the event-level split. Audio features are item metadata rather than labels, but strict reproducibility and leakage prevention require fitting numeric scaling from training items only and reusing that fitted transformer for validation/test.
6. **Genre fields:** the source uses one genre value per row; cleaning consolidates repeated rows into a multi-label genre string. It is not a curated taxonomy.
7. **Popularity baseline:** it is not personalized and has low catalog coverage by design.
8. **Evaluation maturity:** only the popularity model has results. No ALS, KNN, LightFM, diversity-aware objective, confidence intervals, or test-set scores are available.
9. **Feature code quality:** the Phase 5 feature matrix is sparse but standardized numeric values make most entries nonzero; the matrix representation is retained to align with later sparse-feature consumers.

## 8. Next technical steps

1. Correct Phase 5 scaling to fit on training-only item metadata or document an unsupervised transductive protocol consistently.
2. Review ambiguous mappings and investigate why the source snapshot has only 47 users.
3. Implement implicit ALS using the training matrix; tune only against validation.
4. Implement content KNN and per-user history profiles using the item matrix.
5. Implement LightFM + WARP with interactions and item metadata supplied separately through LightFM's API.
6. Evaluate all models on the same user set, candidate catalog, and frozen test data after model choices are complete.
7. Report confidence intervals or per-user distributions where practical; do not infer general superiority from small aggregate differences.

## 9. Related project artifacts

- Detailed outputs and reports live under `data/processed/`.
- Python source is under `src/`.
- The original project requirements and planned modeling protocol are in [claude.md](../claude.md).
- The repository quick-start is in [README.md](../README.md).
