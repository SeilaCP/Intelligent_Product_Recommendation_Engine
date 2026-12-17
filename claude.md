# CLAUDE.md — Music Recommendation Using K-Means Clustering

## 1. Project Objective

Build a music recommendation system using K-Means Clustering and Euclidean Distance.

The system uses cleaned Spotify track data to group similar songs based on their music characteristics.

Users can enter a music name through a Streamlit application. The system finds the corresponding track, identifies its cluster, and recommends similar tracks from that same cluster based on Euclidean distance.

**Current scope:** Feature Engineering → K-Means Clustering → Centroid Export → Music Recommendation → Streamlit Application.

Do not implement ALS, LightFM, or other recommendation algorithms in this version.

---

## 2. Input Dataset

Source file:

`data/raw/clean_track.csv`

Inspect the actual dataset before writing processing code.

Identify:
- Track name column.
- Artist name column.
- Track ID column, if available.
- Genre column.
- Numerical feature columns.

Never assume column names without checking the actual CSV.

---

## 3. Feature Engineering

Select these 10 features:

| Feature | Type |
|---|---|
| Genre | Categorical |
| Danceability | Numerical |
| Energy | Numerical |
| Valence | Numerical |
| Acousticness | Numerical |
| Instrumentalness | Numerical |
| Speechiness | Numerical |
| Tempo | Numerical |
| Loudness | Numerical |
| Duration | Numerical |

### Processing Requirements

**Genre:**
- Inspect whether each track has one genre or multiple genres.
- Encode genres using appropriate one-hot or multi-hot encoding.
- Preserve the mapping between genres and encoded columns.

**Numerical features:**
- Convert values to numeric types.
- Handle missing values appropriately.
- Check invalid values and outliers.
- Use StandardScaler or another justified scaling method.

Important:
- Apply the same preprocessing to every track.
- Do not fit the scaler or encoder separately during recommendation.
- Save fitted preprocessing objects for reuse.
- Keep original track information for displaying recommendations.

---

## 4. K-Means Clustering

Use K-Means from Scikit-learn.

Input:
- Encoded Genre features.
- Scaled numerical features.

Implementation:
1. Prepare the complete feature matrix.
2. Determine a reasonable number of clusters.
3. Use the Elbow Method and Silhouette Score to compare candidate cluster counts.
4. Select and document the final K.
5. Train K-Means.
6. Assign each track a cluster ID.
7. Extract cluster centroids.

Use a fixed random_state for reproducibility.

Example:

```python
from sklearn.cluster import KMeans

model = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

cluster_labels = model.fit_predict(X)
```

The number of clusters must be selected based on actual experiments, not assumed to be five.

---

## 5. Export Results

Save these files:

### A. cluster.csv

Contains one row per cluster.

Required information:
- cluster_id
- Centroid values for all processed features.

Keep the centroid representation consistent with the fitted preprocessing space. If exporting human-readable centroids, also provide decoded or inverse-transformed values where meaningful.

I will manually assign names to clusters later.

Do not automatically generate cluster names.

### B. clean_track_clustered.csv

Contains:
- Original track information.
- Original selected feature values.
- cluster_id.

Do not remove important columns such as track name and artist name.

### C. Preprocessing and Model Artifacts

Save:
- K-Means model.
- Scaler.
- Genre encoder.
- Feature column configuration.
- Any mappings required to reproduce preprocessing.

Use Joblib for model and preprocessing artifacts.

The Streamlit application must load these saved artifacts instead of retraining K-Means.

---

## 6. Music Recommendation Logic

The recommendation system must follow this exact process:

1. Receive a music name from the user.
2. Search the track in `clean_track_clustered.csv`.
3. Display the matched track and artist.
4. If multiple tracks have the same name, allow the user to select the correct artist.
5. Retrieve the track's cluster ID.
6. Retrieve its processed feature vector.
7. Filter the dataset to tracks belonging to the same cluster.
8. Exclude the selected track itself.
9. Calculate Euclidean distance between the input track and candidate tracks.
10. Sort candidates by ascending distance.
11. Return the Top 10 most similar tracks.

Distance formula:

```python
from sklearn.metrics.pairwise import euclidean_distances

distances = euclidean_distances(
    selected_track_vector,
    candidate_track_vectors
)
```

Important:
- Calculate distances using the same encoded and scaled feature space used during clustering.
- Do not calculate distances using unscaled raw numerical features.
- Exclude the selected track from recommendations.
- Avoid duplicate recommendations.
- Display track name, artist, cluster ID, and distance.

The same-cluster filtering step must happen before calculating recommendation distances.

---

## 7. Streamlit Application

Create a simple and clean interface.

### Main Features

**Music Search**
- Text input for music name.
- Search tracks in the cleaned dataset.
- Handle missing and ambiguous results.
- Allow artist selection when track names are duplicated.

**Selected Track Information**
Display:
- Track name.
- Artist.
- Cluster ID.
- Available music features.

**Recommended Tracks**
Display:
- Top 10 similar songs.
- Artist name.
- Euclidean distance.
- Cluster ID.

### User Experience

- Show clear error messages when a track cannot be found.
- Show a useful message when no candidates are available.
- Avoid exposing technical implementation details to normal users.
- Keep the interface simple and easy to understand.

Do not build unnecessary dashboards or authentication features.

---

## 8. Project Folder Structure

Use this structure (the K-Means code lives in `src/features.py`, `src/train.py` and `src/predict.py`; `tests/test_structure.py` checks the full list):

```text
music-recommendation/
├── data/
│   ├── raw/                         # Original Last.fm and Spotify files
│   ├── interim/                     # Cleaned data and track matches
│   └── processed/                   # Model inputs, matrices and splits
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_model_evaluation.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── integration.py               # Match Last.fm tracks to Spotify
│   ├── features.py
│   ├── split.py                     # Split each user's history by time
│   ├── train.py                     # Run training for the selected model
│   ├── evaluate.py
│   ├── metrics.py
│   ├── predict.py                   # Generate ranked recommendations
│   └── utils.py
├── models/
│   ├── config.py
│   ├── popularity.py
│   ├── implicit_als.py
│   ├── content_knn.py
│   ├── lightfm_hybrid.py
│   └── artifacts/                   # Saved models and fitted preprocessors
│       ├── popularity/
│       ├── implicit_als/
│       ├── content_knn/
│       └── lightfm/
├── api/
│   ├── main.py
│   └── schemas.py
├── app/
│   └── streamlit_app.py
├── configs/
│   └── config.yaml
├── tests/
├── reports/
│   ├── figures/
│   ├── metrics.json
│   └── model_comparison.csv
├── docs/
├── .github/workflows/ci.yaml
├── .env.example
├── .gitignore
├── .dockerignore
├── Dockerfile
├── Makefile
├── pyproject.toml
├── uv.lock
├── claude.md
└── README.md
```

---

## 9. Coding Rules

1. Use clean and modular Python code.
2. Use meaningful variable and function names.
3. Separate preprocessing, clustering, and recommendation logic.
4. Avoid duplicated code.
5. Use relative paths or centralized configuration.
6. Never modify the original CSV.
7. Validate columns before processing.
8. Handle missing values and incorrect data types.
9. Save reusable preprocessing and model artifacts.
10. Use the same feature order during training and recommendation.
11. Avoid unnecessary dependencies.
12. Write simple tests for important functions.

---

## 10. Development Workflow

Work in the following order:

**Phase 1 — Dataset Inspection**
- Inspect `clean_track.csv`.
- Verify columns and data types.
- Identify missing values and duplicates.
- Confirm the track and artist identifiers.

**Phase 2 — Feature Engineering**
- Select the 10 specified features.
- Encode Genre.
- Process numerical features.
- Scale the features.
- Save preprocessing artifacts.

**Phase 3 — K-Means Clustering**
- Experiment with different cluster counts.
- Evaluate using Elbow Method and Silhouette Score.
- Train the final model.
- Assign cluster IDs.
- Extract centroids.

**Phase 4 — Export Results**
- Save `cluster.csv`.
- Save `clean_track_clustered.csv`.
- Save model and preprocessing artifacts.

**Phase 5 — Recommendation Engine**
- Implement music search.
- Implement same-cluster filtering.
- Calculate Euclidean distances.
- Return Top 10 recommendations.
- Test missing and duplicated track names.

**Phase 6 — Streamlit Application**
- Build the search interface.
- Display the selected track.
- Display recommended tracks.
- Handle errors and empty results.

**Phase 7 — Testing**
- Test preprocessing consistency.
- Test cluster assignments.
- Test recommendation ranking.
- Verify that the selected song is excluded.
- Verify that recommendations belong to the same cluster.

---

## 11. How Claude Should Work

Act as a Data Science mentor and Python developer.

For each phase:

1. Inspect the existing project before creating files.
2. Explain the objective in simple English.
3. Identify the required tasks.
4. Implement only the current phase.
5. Explain important code and decisions.
6. Run simple tests or validation checks.
7. Report generated files and results.
8. Wait for approval before proceeding to the next phase.

Do not implement the entire project in one response.

Prioritize correctness, simplicity, reproducibility, and understandable code.

### Current Task

Start with **Phase 1 — Dataset Inspection**.

Inspect `data/raw/clean_track.csv` and report:
- Actual column names.
- Dataset shape.
- Missing values.
- Duplicate records.
- Data types.
- Whether Genre contains one or multiple labels per track.

Do not start clustering or build the Streamlit application yet.