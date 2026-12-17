# Music Recommendation Engine

This project recommends similar Spotify tracks using genre and audio features, K-Means clustering, and Euclidean distance. It does not use Last.fm, ALS, LightFM, or other recommendation models.

## Project structure

See `tests/test_structure.py` for the full list. Where the K-Means work lives:

| File | What it does |
|---|---|
| `src/features.py` | feature engineering, saves the fitted preprocessors |
| `src/train.py` | K-Means clustering and export |
| `src/predict.py` | recommendations (same cluster, Euclidean distance) |
| `app/streamlit_app.py` | Streamlit app |
| `models/artifacts/` | saved K-Means model and preprocessors (`.joblib`) |

Other files in the tree (`data_loader`, `preprocessing`, `integration`, `split`, `evaluate`, `metrics`, `utils`, `api/`, `models/*.py`, notebooks) are empty placeholders for now.

## K-Means music recommendation workflow

The source dataset is `data/raw/spotify/clean_track.csv`. The workflow keeps one row per track ID, multi-hot encodes all genres associated with that track, median-imputes missing or invalid numerical values, and scales the numerical features. It reports 1.5*IQR outliers without removing them. The source CSV is never modified.

### Phase 2: Feature engineering

```powershell
.\.venv\Scripts\python.exe -m src.features
```

Saves the genre encoder, numeric imputer, scaler, and feature configuration under `models/artifacts/`.

### Phases 3 and 4: Clustering and export

```powershell
.\.venv\Scripts\python.exe -m src.train
```

Compares K values from 2 through 10 using inertia and sampled silhouette scores, selects K using the highest sampled silhouette score (ties prefer fewer clusters), fits the final model, and saves:

- `models/artifacts/kmeans_model.joblib`
- `data/processed/cluster.csv`
- `data/processed/clean_track_clustered.csv`
- `reports/kmeans_evaluation.json`

On the current dataset, K=2 was selected (sampled silhouette 0.2305); the inertia elbow diagnostic points to K=6. This difference is recorded in the evaluation report. Centroids remain in the encoded and scaled feature space. Cluster names are not generated.

### Phases 5 and 6: Recommendations and application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

The app loads the saved model and preprocessing artifacts, searches tracks by name, allows artist selection for ambiguous results, and recommends the ten nearest tracks from the selected track's cluster.

### Phase 7: Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```