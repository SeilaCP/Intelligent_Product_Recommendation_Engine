# Intelligent_Product_Recommendation_Engine
# Intelligent Product Recommendation Engine

This project develops a hybrid music recommendation system using Last.fm 1K listening histories and the Spotify Tracks Dataset.

Project documentation is in the [docs folder](./docs/README.md), including the technical report, function reference, and project flowchart.

## Phase 1 and Phase 2

Run the data understanding and exploratory data analysis pipeline:

```powershell
.\.venv\Scripts\python.exe -m src.eda.phase1_phase2
```

Generated outputs:

- `data/processed/data_dictionary.csv`
- `data/processed/phase1_phase2_summary.json`
- `data/processed/plots/`

The current source datasets are:

- `data/spotify/clean_lastfm.csv`
- `data/spotify/clean_track.csv`

The implemented pipeline writes derived data to `data/processed/` and leaves the source CSVs unchanged. The current model implementation is the popularity baseline; other recommendation models remain planned.

## Phase 3

Run the data cleaning pipeline:

```powershell
.\.venv\Scripts\python.exe -m src.data.cleaning
```

Generated outputs:

- `data/processed/clean_lastfm.csv`
- `data/processed/clean_track.csv`
- `data/processed/phase3_cleaning_report.json`

## Phase 4

Run exact and fuzzy track integration:

```powershell
.\.venv\Scripts\python.exe -m src.data.integration
```

Generated outputs:

- `data/processed/track_mapping.csv`
- `data/processed/phase4_integration_report.json`

## Phase 5

Run collaborative and content feature engineering:

```powershell
.\.venv\Scripts\python.exe -m src.features.engineering
```

Generated outputs include `interactions.csv`, `user_mapping.csv`, `track_indices.csv`, `item_features.csv`, and `item_feature_matrix.npz`.

## Phase 6

Run feature distribution and selection analysis:

```powershell
.\.venv\Scripts\python.exe -m src.features.analysis
```

Generated outputs include `phase6_feature_analysis.json`, `phase6_numeric_feature_summary.csv`, `phase6_genre_summary.csv`, and Phase 6 plots.

## Phase 7

Prepare chronological train, validation, and test datasets:

```powershell
.\.venv\Scripts\python.exe -m src.data.preparation
```

Generated outputs include split interaction CSVs, `train_user_item_matrix.npz`, and `phase7_preparation_report.json`.

## Popularity baseline

Train and evaluate the first recommendation model:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.evaluate_popularity
```

Generated outputs include popularity rankings, recommendations, validation metrics, and catalog coverage.