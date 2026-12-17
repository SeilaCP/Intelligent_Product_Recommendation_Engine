from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import euclidean_distances

from src.config import PROJECT_ROOT
from src.spotify_feature_engineering import load_preprocessors, transform_track_features


RECOMMENDATION_COLUMNS = [
    "track_id",
    "track_name",
    "artists",
    "cluster_id",
    "distance",
]


@dataclass
class RecommendationData:
    tracks: pd.DataFrame
    feature_matrix: np.ndarray
    feature_columns: tuple[str, ...]


def load_recommendation_data(
    project_root: Path = PROJECT_ROOT,
) -> RecommendationData:
    processed_path = project_root / "data" / "processed" / "clean_track_clustered.csv"
    artifacts_dir = project_root / "artifacts"
    clustered_tracks = pd.read_csv(processed_path, low_memory=False)
    if "cluster_id" not in clustered_tracks.columns:
        raise ValueError("The clustered track file is missing cluster_id.")

    preprocessors = load_preprocessors(artifacts_dir)
    tracks, feature_matrix = transform_track_features(clustered_tracks, preprocessors)
    model: KMeans = joblib.load(artifacts_dir / "kmeans_model.joblib")

    if feature_matrix.shape[1] != model.cluster_centers_.shape[1]:
        raise ValueError("Saved model and preprocessing artifacts use different feature counts.")
    if len(tracks) != len(model.labels_):
        raise ValueError("Saved model and clustered track file contain different track counts.")
    if tracks["track_id"].duplicated().any():
        raise ValueError("The clustered track file contains duplicate track IDs.")
    if tracks["cluster_id"].isna().any():
        raise ValueError("The clustered track file contains missing cluster IDs.")
    model_cluster_ids = set(range(model.n_clusters))
    track_cluster_ids = set(pd.to_numeric(tracks["cluster_id"], errors="raise").astype(int))
    if not track_cluster_ids.issubset(model_cluster_ids):
        raise ValueError("The clustered track file contains unknown cluster IDs.")

    return RecommendationData(
        tracks=tracks.reset_index(drop=True),
        feature_matrix=feature_matrix,
        feature_columns=preprocessors.config.feature_columns,
    )


def search_tracks(query: str, tracks: pd.DataFrame) -> pd.DataFrame:
    normalized_query = query.strip().casefold()
    if not normalized_query:
        return tracks.iloc[0:0].copy()

    track_names = tracks["track_name"].astype(str)
    exact_matches = track_names.str.casefold().eq(normalized_query)
    if exact_matches.any():
        return tracks.loc[exact_matches].copy()

    partial_matches = track_names.str.contains(query.strip(), case=False, regex=False, na=False)
    return tracks.loc[partial_matches].copy()


def recommend_similar_tracks(
    track_id: str,
    recommendation_data: RecommendationData,
    top_n: int = 10,
) -> pd.DataFrame:
    if top_n < 1:
        raise ValueError("top_n must be greater than zero.")
    tracks = recommendation_data.tracks
    matching_positions = np.flatnonzero(
        tracks["track_id"].astype(str).to_numpy() == str(track_id)
    )
    if len(matching_positions) != 1:
        raise ValueError(f"Expected one selected track with ID {track_id!r}.")

    selected_position = int(matching_positions[0])
    selected_cluster = tracks.iloc[selected_position]["cluster_id"]
    same_cluster = tracks["cluster_id"].to_numpy() == selected_cluster
    different_track = tracks["track_id"].astype(str).to_numpy() != str(track_id)
    candidate_positions = np.flatnonzero(same_cluster & different_track)
    if len(candidate_positions) == 0:
        return pd.DataFrame(columns=RECOMMENDATION_COLUMNS)

    candidate_features = recommendation_data.feature_matrix[candidate_positions]
    distances = euclidean_distances(
        recommendation_data.feature_matrix[selected_position : selected_position + 1],
        candidate_features,
    ).ravel()
    candidates = tracks.iloc[candidate_positions].copy()
    candidates["distance"] = distances
    candidates = candidates.sort_values(
        ["distance", "track_name", "artists"],
        ascending=[True, True, True],
        kind="stable",
    )
    candidates["_name_key"] = candidates["track_name"].astype(str).str.strip().str.casefold()
    candidates["_artist_key"] = candidates["artists"].astype(str).str.strip().str.casefold()
    candidates = candidates.drop_duplicates(
        subset=["_name_key", "_artist_key"],
        keep="first",
    )
    return candidates.loc[:, RECOMMENDATION_COLUMNS].head(top_n).reset_index(drop=True)
