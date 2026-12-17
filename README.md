# Music Recommendation Engine

This project combines a Spotify content-based recommender using K-Means and Euclidean distance with Last.fm user-based collaborative filtering.

## Last.fm interaction preparation

Aggregate the cleaned listening history at `data/raw/spotify/lastfm_clean.csv` into user-track play counts:

```powershell
.\.venv\Scripts\python.exe -m src.lastfm_preparation
```

Outputs are `data/processed/lastfm_user_track_counts.csv` and `reports/lastfm_preparation.json`. Exact repeated events with the same user, normalized artist and track keys, and timestamp are removed before aggregation. Suspicious users remain included and are flagged in the interaction output.

The supplied file currently has 8,258 scrobbles from 4 users and 18 distinct artist-track identities. This small sample is suitable for validating preparation, but is not sufficient for meaningful user-based collaborative-filtering or hybrid evaluation on the Last.fm 1K dataset.

## K-Means music recommendation workflow

The source dataset is `data/raw/spotify/clean_track.csv`. The workflow keeps one row per track ID, multi-hot encodes all genres associated with that track, median-imputes missing or invalid numerical values, and scales the numerical features. It reports 1.5*IQR outliers without removing them. The source CSV is never modified.

### Phase 2: Feature engineering

```powershell
.\.venv\Scripts\python.exe -m src.spotify_feature_engineering
```

Saves the genre encoder, numeric imputer, scaler, and feature configuration under `artifacts/`.

### Phases 3 and 4: Clustering and export

```powershell
.\.venv\Scripts\python.exe -m src.kmeans_clustering
```

Compares K values from 2 through 10 using inertia and sampled silhouette scores, selects K using the highest sampled silhouette score (ties prefer fewer clusters), fits the final model, and saves:

- `artifacts/kmeans_model.joblib`
- `data/processed/cluster.csv`
- `data/processed/clean_track_clustered.csv`
- `reports/kmeans_evaluation.json`

On the current dataset, K=2 was selected (sampled silhouette 0.2305); the inertia elbow diagnostic points to K=6. This difference is recorded in the evaluation report. Centroids remain in the encoded and scaled feature space. Cluster names are not generated.

### Track matching

Match Last.fm artist-track identities against the existing clustered Spotify catalog:

```powershell
.\.venv\Scripts\python.exe -m src.lastfm_matching
```

Only unique normalized artist-and-track matches enter the KNN data. Candidate IDs for ambiguous matches are retained in `data/processed/lastfm_spotify_track_mapping.csv` for review. The match coverage and mapped interactions are saved under `reports/lastfm_matching.json` and `data/processed/`.

### User KNN and evaluation

```powershell
.\.venv\Scripts\python.exe -m src.recommendation.evaluation
```

Fits user-based KNN with cosine similarity over log-scaled play counts, excluding users flagged as suspicious. Saves `artifacts/user_knn_model.joblib` and compares content-based, collaborative, and hybrid recommendations using a per-user held-out interaction split. Metrics and the evaluation protocol are saved in `reports/hybrid_evaluation.json`. The content/K-Means model is loaded from its existing artifacts and is not retrained.

The supplied Last.fm file has only 4 users and 18 track identities. On the current catalog, 4 identities map uniquely, 9 are ambiguous, and 5 are unmatched; the evaluation has only 3 eligible users. The resulting metrics are a pipeline smoke test, not reliable evidence of recommendation quality. Review ambiguous mappings or supply a representative Last.fm 1K dataset before drawing conclusions.

### Hybrid application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

The app loads the saved content and KNN artifacts, accepts a Last.fm listener and seed track, allows artist selection for duplicate track names, and combines same-cluster content recommendations with similar listeners' preferences using weighted reciprocal-rank fusion.

### Phase 7: Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```