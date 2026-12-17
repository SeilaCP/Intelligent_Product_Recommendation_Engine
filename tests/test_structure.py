from pathlib import Path


def test_kmeans_project_files_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    required_paths = [
        "data/raw/spotify/clean_track.csv",
        "data/processed/clean_track_clustered.csv",
        "data/processed/cluster.csv",
        "artifacts/genre_encoder.joblib",
        "artifacts/numeric_imputer.joblib",
        "artifacts/scaler.joblib",
        "artifacts/feature_config.joblib",
        "artifacts/kmeans_model.joblib",
        "src/config.py",
        "src/spotify_feature_engineering.py",
        "src/kmeans_clustering.py",
        "src/lastfm_preparation.py",
        "src/lastfm_matching.py",
        "src/recommendation/recommender.py",
        "src/recommendation/collaborative.py",
        "src/recommendation/hybrid_recommender.py",
        "src/recommendation/evaluation.py",
        "app/streamlit_app.py",
        "reports/kmeans_evaluation.json",
        "tests/test_lastfm_matching.py",
        "tests/test_collaborative.py",
        "tests/test_hybrid_recommender.py",
        "tests/test_hybrid_evaluation.py",
    ]
    assert all((root / path).exists() for path in required_paths)
