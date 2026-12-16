# CLAUDE.md — Hybrid Music Recommendation System

## 1. Project Overview

Build an intermediate-level Hybrid Music Recommendation System using:

- **Last.fm 1K:** User listening history and interaction data.
- **Spotify Tracks Dataset:** Track metadata, genres, and audio features.

### Main Objective

Develop and compare four recommendation approaches:

1. Popularity-Based Recommendation
2. Implicit ALS (Collaborative Filtering)
3. Content-Based KNN
4. LightFM + WARP (Hybrid Recommendation)

The research objective is to investigate:

**Does combining user listening behavior with Spotify audio features improve recommendation quality compared with collaborative-only and content-only approaches?**

### Technologies

- Python
- Pandas, NumPy, SciPy
- Matplotlib, Seaborn
- Scikit-learn
- Implicit
- LightFM
- Jupyter Notebook
- Streamlit (application stage)

---

## 2. Development Pipeline

Follow this order. Do not skip stages without a clear reason.

### Phase 1 — Data Understanding
- Load both datasets.
- Inspect shape, columns, data types, and sample records.
- Understand the meaning of each feature.
- Identify unique users, artists, and tracks.
- Create a data dictionary.

### Phase 2 — Exploratory Data Analysis (EDA)

**Last.fm:**
- Listening events per user.
- Listening events per track.
- Most popular artists and songs.
- User activity distribution.
- Listening behavior over time.
- Long-tail distribution.

**Spotify:**
- Genre distribution.
- Track popularity.
- Audio feature distributions.
- Track duration distribution.
- Correlation between audio features.

Use appropriate histograms, bar charts, box plots, scatter plots, and heatmaps.

Document meaningful findings instead of generating charts without explanations.

### Phase 3 — Data Cleaning

**Last.fm:**
- Handle missing essential values.
- Check exact duplicate listening events.
- Validate timestamps.
- Normalize artist and track names.
- Investigate unusual user activity.

**Spotify:**
- Handle missing essential values.
- Check duplicate track IDs.
- Validate numeric feature ranges.
- Handle missing audio features.
- Normalize artist and track names.
- Preserve multi-label genres when appropriate.

Do not automatically remove repeated listening events. They may represent genuine repeated listens.

### Phase 4 — Data Integration
- Match Last.fm tracks with Spotify tracks.
- Normalize text before matching.
- Perform exact matching first.
- Use fuzzy matching for unmatched records.
- Review ambiguous matches.
- Save a reusable track mapping table.
- Calculate matching coverage.

Never assume every Last.fm track exists in Spotify.

### Phase 5 — Feature Engineering

**Collaborative Features:**
- user_index
- track_index
- play_count
- interaction_strength

Aggregate listening events by user and track.

Consider `log1p(play_count)` to reduce extreme interaction values.

**Content Features:**
- Genre
- Danceability
- Energy
- Valence
- Acousticness
- Instrumentalness
- Speechiness
- Tempo
- Loudness
- Duration

### Phase 6 — Feature Analysis and Selection
- Inspect feature distributions.
- Check correlations and redundant features.
- Identify useful features for recommendation.
- Use domain knowledge and model performance to guide selection.
- Document feature selection decisions.

Do not remove features based only on correlation.

### Phase 7 — Data Preparation

Prepare:
1. User-item interaction matrix.
2. Item-feature matrix.
3. Train, validation, and test datasets.
4. Consistent user and item ID mappings.

Use chronological splitting within users for personalized evaluation.

Avoid data leakage:
- Fit transformations using training data only.
- Do not use future interactions in training.
- Keep validation and test data separate.

---

## 3. Model Development

Implement the following four models in order. Each model must have its own implementation, recommendation function, and evaluation results.

### Model 1 — Popularity-Based Recommendation

**Priority:** 1  
**Role:** Baseline

Purpose:
Recommend globally popular tracks to users without personalized preference learning.

Input:
- Track ID
- Total listening events
- Number of unique listeners

Experiments:
- Rank tracks by total play count.
- Rank tracks by number of unique listeners.
- Compare both ranking strategies.

Primary library: Pandas.

Output:
- Top-N globally popular tracks.
- Ranked recommendation list.

### Model 2 — Implicit ALS

**Priority:** 2  
**Role:** Collaborative Filtering Benchmark

Purpose:
Learn hidden user and track preferences from listening behavior.

Input:
- User-item interaction matrix.
- Interaction strength derived from listening events.

Library:
- `implicit`
- SciPy sparse matrices

Implementation requirements:
- Build a sparse user-item matrix.
- Train Alternating Least Squares.
- Generate personalized recommendations.
- Exclude tracks already present in training history.
- Maintain consistent user and item mappings.

Initial experiments:
- Factors: 32, 64, 128.
- Regularization: 0.01, 0.1.
- Compare recommendation quality.

Understand that implicit feedback represents positive interactions. Missing interactions are unknown, not confirmed dislikes.

### Model 3 — Content-Based KNN

**Priority:** 3  
**Role:** Content-Based Benchmark

Purpose:
Recommend tracks based on similarity between Spotify audio features and genres.

Input:
- Danceability
- Energy
- Valence
- Acousticness
- Instrumentalness
- Speechiness
- Tempo
- Loudness
- Duration
- Genre features

Library:
- Scikit-learn
- StandardScaler
- NearestNeighbors

Implementation requirements:
- Select appropriate numerical features.
- Handle missing values.
- Scale numerical features.
- Encode genres where appropriate.
- Calculate cosine similarity.
- Retrieve nearest tracks.
- Build user preference profiles from previously listened-to tracks.

Initial experiments:
- Cosine similarity.
- Euclidean distance.
- Different values of K.

Do not treat recommending similar tracks to one selected song as complete personalized recommendation. Also implement recommendations based on a user's listening history.

### Model 4 — LightFM + WARP

**Priority:** 4  
**Role:** Main Hybrid Model

Purpose:
Combine collaborative listening behavior and Spotify item metadata.

Library:
- LightFM
- SciPy sparse matrices

Input 1 — User-item interactions:
- User IDs
- Track IDs
- Interaction strengths

Input 2 — Item metadata:
- Genre multi-hot features.
- Binned audio features.
- Other useful track attributes.

Implementation requirements:
- Build the interaction matrix.
- Build the sparse item-feature matrix.
- Keep user and item mappings consistent.
- Train LightFM with WARP loss.
- Generate personalized recommendations.
- Exclude previously consumed tracks.
- Support new items with available metadata where possible.

Initial experiments:
- Components: 32, 64, 128.
- Loss: WARP and BPR.
- Learning rate and regularization.
- Number of training epochs.

Use WARP as the primary configuration. BPR is an optional comparison.

Important:
LightFM combines interactions and item features in its learning process. Do not simply concatenate audio features with interaction columns.

---

## 4. Model Comparison and Evaluation

Compare all four models using a consistent evaluation protocol.

### Evaluation Metrics

| Metric | Purpose |
|---|---|
| Precision@10 | Fraction of recommended tracks that are relevant |
| Recall@10 | Fraction of relevant tracks successfully recommended |
| NDCG@10 | Ranking quality of relevant tracks |
| MAP@10 | Overall ranking performance |
| Catalog Coverage | Proportion of catalog recommended |
| Diversity | Variety of recommended tracks |

### Comparison Table

Create a final comparison table:

| Model | Precision@10 | Recall@10 | NDCG@10 | Coverage |
|---|---|---|---|---|
| Popularity | | | | |
| Implicit ALS | | | | |
| Content KNN | | | | |
| LightFM + WARP | | | | |

Do not invent evaluation results. Populate the table only after running experiments.

### Evaluation Rules

- Use the same test users and test interactions for personalized model comparisons.
- Use chronological user-level splits.
- Exclude training interactions from recommendations.
- Do not train on test interactions.
- Use a consistent candidate catalog.
- Document evaluation assumptions.
- Treat unobserved tracks as unknown rather than explicit negative feedback.
- Compare recommendation quality with coverage and diversity.

---

## 5. Project Folder Structure

Maintain this structure. Add files only when necessary.

```text
music-recommendation/
│
├── data/
│   ├── raw/
│   │   ├── lastfm/
│   │   └── spotify/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda_lastfm.ipynb
│   ├── 03_eda_spotify.ipynb
│   ├── 04_data_cleaning.ipynb
│   ├── 05_data_integration.ipynb
│   ├── 06_feature_engineering.ipynb
│   ├── 07_feature_analysis.ipynb
│   ├── 08_data_preparation.ipynb
│   ├── 09_popularity_baseline.ipynb
│   ├── 10_implicit_als.ipynb
│   ├── 11_content_based_knn.ipynb
│   ├── 12_lightfm_hybrid.ipynb
│   └── 13_model_evaluation.ipynb
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   │   ├── popularity.py
│   │   ├── implicit_als.py
│   │   ├── content_knn.py
│   │   └── lightfm_hybrid.py
│   ├── recommendation/
│   └── evaluation/
│       ├── metrics.py
│       ├── evaluate.py
│       └── comparison.py
│
├── models/
├── app/
│   └── streamlit_app.py
│
├── requirements.txt
├── README.md
└── CLAUDE.md
```

---

## 6. Coding Rules

1. Write clean, readable, modular Python code.
2. Use meaningful variable and function names.
3. Avoid unnecessary code duplication.
4. Separate loading, cleaning, transformation, and modeling.
5. Use reusable functions.
6. Use relative paths or centralized project configuration.
7. Never hardcode machine-specific absolute paths.
8. Never modify raw datasets.
9. Check actual dataset columns before assuming their names.
10. Handle large datasets efficiently.
11. Save processed data and mappings to avoid repeating expensive operations.
12. Fix random seeds where applicable for reproducibility.

---

## 7. Notebook Standards

Each notebook should follow this structure:

1. Objective
2. Required libraries
3. Load data
4. Inspect data
5. Perform analysis or processing
6. Visualize results where appropriate
7. Explain findings
8. Summarize decisions
9. Save outputs when necessary

Every important operation should have a short explanation.

For modeling notebooks, additionally include:
- Model objective.
- Input features.
- Model configuration.
- Training process.
- Recommendation examples.
- Evaluation results.
- Limitations.

---

## 8. Important Development Rules

- Work one phase at a time.
- Do not skip EDA or cleaning.
- Do not invent dataset columns or features.
- Inspect actual data before writing preprocessing code.
- Explain why a cleaning or feature-selection decision is necessary.
- Preserve meaningful listening behavior.
- Validate track matching before model training.
- Avoid data leakage.
- Test important functions with small samples.
- Avoid unnecessary libraries and complicated architecture.
- Do not implement all models in one response.
- Do not claim a model performs better without evaluation results.

---

## 9. How Claude Should Work

Act as a Data Science mentor and Python developer.

For each phase:

1. Explain the objective in simple, intermediate-level English.
2. Inspect the existing project before creating files.
3. Identify the required tasks.
4. Implement only the current phase.
5. Explain the code and important decisions.
6. Run simple tests or validation checks.
7. Report generated files and results.
8. Identify the next phase without implementing it automatically.

Prioritize correctness, understandable code, reproducibility, and learning over unnecessary complexity.

---

## 10. Current Development Priority

Start with:

**Phase 1 — Data Understanding and Phase 2 — EDA.**

Selected datasets:

- Last.fm 1K: `matthewfranglen/lastfm-1k`
- Spotify: `maharshipandya/spotify-tracks-dataset`

First inspect the existing project structure and downloaded datasets.

Do not download duplicate datasets if they are already available.

Do not proceed to cleaning until initial data inspection and EDA findings are documented.

After data preparation, implement models in this order:

1. Popularity baseline.
2. Implicit ALS.
3. Content-Based KNN.
4. LightFM + WARP.
5. Model evaluation and comparison.

**The main research model is LightFM + WARP. The other three models serve as baselines and comparison approaches.**