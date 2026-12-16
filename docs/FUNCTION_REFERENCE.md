# Function Reference

This reference describes implemented Python functions and their input/output contracts. `DataFrame` and sparse matrix types refer to pandas and SciPy respectively.

## Data profiling — `src.data.profiling`

| Function | Inputs | Returns / side effects |
|---|---|---|
| `resolve_project_root()` | None | Absolute `Path` for the repository root, inferred from the module location. |
| `load_lastfm(path=None)` | Optional CSV `Path`; defaults to `data/spotify/clean_lastfm.csv`. | Last.fm `DataFrame`; raises `ValueError` if expected columns are absent. |
| `load_spotify(path=None)` | Optional CSV `Path`; defaults to `data/spotify/clean_track.csv`. | Spotify `DataFrame`; raises `ValueError` if expected columns are absent. |
| `build_data_dictionary(frame, dataset_name)` | Input `DataFrame`, name string. | DataFrame with column name, dtype, null counts/rate, distinct count, and up to three sample values. |
| `save_json(payload, path)` | JSON-serializable dictionary, output `Path`. | `None`; creates parent folders and writes indented UTF-8 JSON. |

## Phase 1–2 EDA — `src.eda.phase1_phase2`

| Function | Inputs | Returns / side effects |
|---|---|---|
| `top_counts(frame, column, limit=20)` | DataFrame, column name, count limit. | DataFrame of value and count, descending. |
| `run(lastfm_path=None, spotify_path=None)` | Optional paths for the two input CSVs. | Summary dictionary; writes `data_dictionary.csv`, `phase1_phase2_summary.json`, and seven plots under `data/processed/plots/`. |
| `parse_args()` | CLI arguments `--lastfm`, `--spotify`. | Parsed `argparse.Namespace`. |

Run: `python -m src.eda.phase1_phase2`.

## Phase 3 cleaning — `src.data.cleaning`

| Function | Inputs | Returns / side effects |
|---|---|---|
| `normalize_text(value)` | Scalar text-like value. | Unicode NFKC-normalized string with outer whitespace removed and repeated whitespace collapsed; null becomes empty string. |
| `clean_lastfm(frame)` | Last.fm input DataFrame containing required ID, user, timestamp, artist, and track columns. | `(cleaned_dataframe, report_dict)`. Adds parsed date fields and normalized artist/title fields and match keys. Does not remove repeated plays with distinct timestamps. |
| `clean_spotify(frame)` | Spotify input DataFrame with required catalog and audio-feature fields. | `(cleaned_dataframe, report_dict)`. Removes exact duplicate and invalid rows, aggregates each Spotify ID to one row, and joins its genres using `|`. |
| `run(lastfm_path=None, spotify_path=None)` | Optional input paths; defaults to the existing source CSVs. | Report dictionary; writes cleaned CSVs and `phase3_cleaning_report.json` under `data/processed/`. |
| `parse_args()` | CLI arguments `--lastfm`, `--spotify`. | Parsed namespace. |

Run: `python -m src.data.cleaning`.

## Phase 4 integration — `src.data.integration`

| Function | Inputs | Returns / side effects |
|---|---|---|
| `normalize_match_text(value)` | Artist/title value. | ASCII-oriented lowercased key with diacritics stripped and punctuation normalized to spaces. |
| `build_unique_lastfm_pairs(lastfm)` | Last.fm event DataFrame with artist name, track name, MusicBrainz track ID. | Unique pair DataFrame with normalized artist and track keys; blank keys are excluded. |
| `build_spotify_lookup(spotify)` | Clean Spotify track DataFrame with artist, title, Spotify ID. | `(spotify_dataframe_with_keys, grouped_lookup)` where lookup groups by normalized artist/title. |
| `integrate_tracks(lastfm, spotify, fuzzy_threshold=90)` | Last.fm and Spotify DataFrames; RapidFuzz score threshold. | `(mapping_dataframe, report_dict)`. Mapping includes candidate Spotify IDs, exact/fuzzy type, confidence, and ambiguity flag. |
| `run(lastfm_path=None, spotify_path=None)` | Optional clean processed CSV paths. | Report dictionary; writes `track_mapping.csv` and `phase4_integration_report.json`. |
| `parse_args()` | CLI `--lastfm`, `--spotify`. | Parsed namespace. |

Run: `python -m src.data.integration`.

**Matching interpretation:** fuzzy matching is a suggestion mechanism, not proof of identity. Ambiguous candidates are flagged. The current Phase 5 path excludes ambiguous rows.

## Phase 5 features — `src.features.engineering`

| Function | Inputs | Returns / side effects |
|---|---|---|
| `resolve_mapping(mapping)` | Candidate mapping DataFrame. | Unambiguous one-row-per-MusicBrainz-ID mapping DataFrame. |
| `build_interactions(lastfm, resolved_mapping)` | Last.fm events and resolved ID mapping DataFrames. | `(interaction_dataframe, user_mapping_dataframe, track_mapping_dataframe)`. Interactions contain user/track indices, play counts, `log1p` strengths, and time boundaries. |
| `build_item_features(spotify, track_mapping)` | Clean Spotify catalog and interaction track-index mapping. | `(catalog_feature_dataframe, csr_matrix, feature_names, metadata)`. Numeric audio columns are standardized and genre labels multi-hot encoded. |
| `run()` | Reads the Phase 3 and Phase 4 processed artifacts. | Summary dictionary; writes interactions, mappings, item features, sparse item matrix, feature names, and report files. |
| `parse_args()` | No custom options. | `argparse.ArgumentParser`. |

Run: `python -m src.features.engineering`.

## Phase 6 analysis — `src.features.analysis`

| Function | Inputs | Returns / side effects |
|---|---|---|
| `find_redundant_pairs(correlation, threshold=0.5)` | Numeric correlation DataFrame and absolute threshold. | List of feature-pair dictionaries whose absolute correlation meets the threshold. |
| `run()` | Reads `item_features.csv` and `interactions.csv`. | Summary dict; writes numeric/genre tables, JSON findings, and four analysis plots. |
| `parse_args()` | No custom options. | Argument parser. |

Run: `python -m src.features.analysis`.

## Phase 7 preparation — `src.data.preparation`

| Function | Inputs | Returns / side effects |
|---|---|---|
| `split_events_chronologically(events, train_fraction=0.70, validation_fraction=0.15)` | Event DataFrame with `user_id`, `timestamp`, and `_event_order`. | `(train_events, validation_events, test_events, report_dict)`. Splits events independently by user in chronological order; test fraction is the remainder. |
| `aggregate_split_events(events)` | One event per row, requiring user ID, Spotify ID, and timestamp. | User-track DataFrame with play count, first/last timestamp, and `log1p` interaction strength. |
| `attach_indexes(interactions, user_mapping, track_mapping)` | Aggregated interactions and user/item index DataFrames. | Indexed interaction DataFrame; raises `ValueError` if an index is missing. |
| `build_user_item_matrix(train, user_count, track_count)` | Indexed training interactions and matrix dimensions. | SciPy CSR matrix whose values are interaction strengths. |
| `run()` | Reads raw Last.fm timestamp/MBID fields plus resolved mapping, index mappings, and item matrix. | Report dictionary; writes chronological split CSVs, evaluation subsets, training matrix, and preparation JSON. |
| `parse_args()` | No custom options. | Argument parser. |

Run: `python -m src.data.preparation`.

**Evaluation labels:** the validation/test evaluation subsets remove tracks seen by that same user during training and tracks not present in the training-observed candidate catalog. They do not remove a track simply because it repeats later in the holdout window.

## Popularity model — `src.models.popularity`

| Function | Inputs | Returns / side effects |
|---|---|---|
| `PopularityRecommender(catalog)` | Catalog DataFrame with `spotify_track_id`, `track_index`. | Recommender with candidate catalog and empty ranking dictionary. |
| `fit(train)` | Training interactions with `user_id`, `spotify_track_id`, and `play_count`. | `self`; creates global rankings by total play count and unique listeners. |
| `recommend(user_id, train, ranking_type="play_count", top_n=10)` | User ID, training rows, ranking choice, and list length. | List of Spotify IDs excluding that user's training tracks. Raises `ValueError` on unknown ranking type. |
| `recommend_for_all_users(users, train, ranking_type="play_count", top_n=10)` | User ID list, training rows, strategy and list length. | Dictionary mapping user IDs to recommendation lists. |
| `run(ranking_type="play_count", top_n=10)` | CLI-run function uses processed training interactions and catalog. | Report dict; writes chosen ranking and recommendations. |
| `parse_args()` | `--ranking` and `--top-n`. | Parsed namespace. |

The model is global, not personalized; personalization here only means filtering out tracks already present in a given user's training history.

## Evaluation — `src.evaluation.metrics`

| Function | Inputs | Returns |
|---|---|---|
| `precision_at_k(recommended, relevant, k)` | Ordered recommendation IDs, relevant ID set, cutoff. | Fraction of first `k` positions that are relevant; denominator is `k`. |
| `recall_at_k(recommended, relevant, k)` | Same plus relevant set. | Fraction of relevant IDs recovered in first `k`; zero if no relevant targets. |
| `ndcg_at_k(recommended, relevant, k)` | Ordered IDs, relevance set, cutoff. | Binary-relevance NDCG. |
| `average_precision_at_k(recommended, relevant, k)` | Ordered IDs, relevance set, cutoff. | AP@k normalized by `min(number_relevant, k)`. |
| `catalog_coverage(recommendations, catalog_size)` | User-to-list mapping and total catalog size. | Fraction of catalog IDs appearing in any list. |
| `genre_diversity(recommendations, item_features, k)` | Recommendations, item DataFrame with pipe-separated genre, cutoff. | Mean pairwise Jaccard distance across each user's recommended genres. |
| `evaluate_rankings(recommendations, relevant_by_user, item_features, catalog_size, k=10)` | User recommendations, ground-truth user sets, genre metadata, catalog size, cutoff. | Dictionary of mean ranking metrics, coverage, diversity, and evaluated-user count. |

## Popularity evaluation — `src.evaluation.evaluate_popularity`

| Function | Inputs | Returns / side effects |
|---|---|---|
| `run(ranking_types=("play_count", "unique_listeners"))` | Ranking strategy tuple; reads training and validation evaluation artifacts. | Dictionary of metrics per strategy; writes ranking CSVs, recommendation CSVs, result JSON, and comparison CSV. |
| `parse_args()` | `--ranking play_count|unique_listeners|both`. | Argument parser. |

Run: `python -m src.evaluation.evaluate_popularity`.
