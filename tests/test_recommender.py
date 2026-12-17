from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.recommendation.recommender import (
    RecommendationData,
    recommend_similar_tracks,
    search_tracks,
)


def _recommendation_data() -> RecommendationData:
    tracks = pd.DataFrame(
        [
            {"track_id": "selected", "track_name": "Input", "artists": "Artist A", "cluster_id": 1},
            {"track_id": "near", "track_name": "Near", "artists": "Artist B", "cluster_id": 1},
            {"track_id": "near-duplicate", "track_name": "Near", "artists": "Artist B", "cluster_id": 1},
            {"track_id": "near-other-artist", "track_name": "Near", "artists": "Artist X", "cluster_id": 1},
            {"track_id": "far", "track_name": "Far", "artists": "Artist C", "cluster_id": 1},
            {"track_id": "other-cluster", "track_name": "Other", "artists": "Artist D", "cluster_id": 2},
        ]
    )
    features = np.asarray([[0.0], [1.0], [0.5], [2.0], [3.0], [0.01]])
    return RecommendationData(
        tracks=tracks,
        feature_matrix=features,
        feature_columns=("scaled_audio_feature",),
    )


def test_search_prefers_exact_names_and_returns_all_artist_matches() -> None:
    tracks = _recommendation_data().tracks
    matches = search_tracks("Input", tracks)

    assert matches["track_id"].tolist() == ["selected"]
    near_matches = search_tracks("Near", tracks)
    assert near_matches["track_id"].tolist() == [
        "near",
        "near-duplicate",
        "near-other-artist",
    ]
    assert near_matches["artists"].nunique() == 2
    assert search_tracks("Missing", tracks).empty
    assert search_tracks("  ", tracks).empty


def test_recommendations_filter_cluster_exclude_input_and_deduplicate() -> None:
    data = _recommendation_data()

    recommendations = recommend_similar_tracks("selected", data, top_n=10)

    assert recommendations["track_id"].tolist() == [
        "near-duplicate",
        "near-other-artist",
        "far",
    ]
    assert recommendations["cluster_id"].eq(1).all()
    assert "selected" not in recommendations["track_id"].tolist()
    assert recommendations["distance"].is_monotonic_increasing


def test_recommendations_return_empty_for_singleton_cluster() -> None:
    data = _recommendation_data()
    data.tracks.loc[1:, "cluster_id"] = 2

    assert recommend_similar_tracks("selected", data).empty


def test_invalid_top_n_is_rejected() -> None:
    with pytest.raises(ValueError, match="top_n"):
        recommend_similar_tracks("selected", _recommendation_data(), top_n=0)
