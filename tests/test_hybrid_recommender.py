from __future__ import annotations

import numpy as np
import pandas as pd

from src.recommendation.collaborative import build_user_knn_model
from src.recommendation.hybrid_recommender import (
    deduplicate_track_variants,
    fuse_ranked_recommendations,
    recommend_hybrid,
)
from src.recommendation.recommender import RecommendationData


def test_rank_fusion_rewards_items_supported_by_both_branches() -> None:
    content = pd.DataFrame(
        [
            {"track_id": "shared", "distance": 0.3},
            {"track_id": "content-first", "distance": 0.1},
            {"track_id": "shared", "distance": 0.2},
        ]
    )
    collaborative = pd.DataFrame(
        [
            {"track_id": "cf-only", "cf_score": 0.4},
            {"track_id": "shared", "cf_score": 0.8},
        ]
    )

    fused = fuse_ranked_recommendations(content, collaborative, top_n=3)

    assert fused["track_id"].iloc[0] == "shared"
    assert fused["hybrid_score"].is_monotonic_decreasing
    assert fused["content_rank"].notna().sum() == 2
    assert fused["collaborative_rank"].notna().sum() == 2
    shared = fused.loc[fused["track_id"].eq("shared")].iloc[0]
    assert shared["content_rank"] == 2
    assert shared["collaborative_rank"] == 1
    assert shared["content_distance"] == 0.2


def test_deduplicates_distinct_ids_for_the_same_normalized_song() -> None:
    recommendations = pd.DataFrame(
        [
            {"track_id": "original", "hybrid_score": 0.02},
            {"track_id": "remaster", "hybrid_score": 0.01},
        ]
    )
    catalog = pd.DataFrame(
        [
            {
                "track_id": "original",
                "track_name": "Song",
                "artists": "The Artist",
            },
            {
                "track_id": "remaster",
                "track_name": "Song - Remastered 2018",
                "artists": "Artist",
            },
        ]
    )

    deduplicated = deduplicate_track_variants(recommendations, catalog)

    assert deduplicated["track_id"].tolist() == ["original"]


def test_hybrid_recommendations_exclude_user_history_and_seed() -> None:
    tracks = pd.DataFrame(
        [
            {"track_id": "seed", "track_name": "Seed", "artists": "Artist", "cluster_id": 1},
            {"track_id": "heard", "track_name": "Heard", "artists": "Artist", "cluster_id": 1},
            {"track_id": "content", "track_name": "Content", "artists": "Artist", "cluster_id": 1},
            {"track_id": "collaborative", "track_name": "Collaborative", "artists": "Artist", "cluster_id": 2},
        ]
    )
    recommendation_data = RecommendationData(
        tracks=tracks,
        feature_matrix=np.asarray([[0.0], [0.1], [0.2], [0.3]]),
        feature_columns=("scaled_audio_feature",),
    )
    interactions = pd.DataFrame(
        [
            {"user_id": "alice", "track_id": "seed", "play_count": 3},
            {"user_id": "alice", "track_id": "heard", "play_count": 1},
            {"user_id": "bob", "track_id": "seed", "play_count": 2},
            {"user_id": "bob", "track_id": "collaborative", "play_count": 4},
        ]
    )
    collaborative_model = build_user_knn_model(interactions)

    recommendations = recommend_hybrid(
        "alice",
        "seed",
        recommendation_data,
        collaborative_model,
        top_n=3,
    )

    assert "seed" not in recommendations["track_id"].tolist()
    assert "heard" not in recommendations["track_id"].tolist()
    assert "content" in recommendations["track_id"].tolist()
    assert "collaborative" in recommendations["track_id"].tolist()
    assert recommendations["hybrid_score"].is_monotonic_decreasing
