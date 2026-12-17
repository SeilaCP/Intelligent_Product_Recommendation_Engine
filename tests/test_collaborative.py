from __future__ import annotations

import pandas as pd
import pytest

from src.recommendation.collaborative import (
    build_user_knn_model,
    recommend_user_tracks,
)


def _interactions() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"user_id": "alice", "track_id": "seed", "play_count": 4, "user_suspicious": False},
            {"user_id": "alice", "track_id": "heard", "play_count": 2, "user_suspicious": False},
            {"user_id": "bob", "track_id": "seed", "play_count": 3, "user_suspicious": False},
            {"user_id": "bob", "track_id": "heard", "play_count": 1, "user_suspicious": False},
            {"user_id": "bob", "track_id": "new", "play_count": 5, "user_suspicious": False},
            {"user_id": "carol", "track_id": "seed", "play_count": 2, "user_suspicious": False},
            {"user_id": "carol", "track_id": "new", "play_count": 2, "user_suspicious": False},
            {"user_id": "bot", "track_id": "bot-only", "play_count": 1000, "user_suspicious": True},
        ]
    )


def test_user_knn_uses_cosine_neighbors_and_excludes_flagged_users() -> None:
    model = build_user_knn_model(_interactions(), neighbor_count=2)

    recommendations = recommend_user_tracks(model, "alice", top_n=5)

    assert model.user_ids == ("alice", "bob", "carol")
    assert model.excluded_suspicious_users == ("bot",)
    assert recommendations["track_id"].tolist() == ["new"]
    assert recommendations["cf_score"].iloc[0] > 0


def test_unknown_user_is_rejected() -> None:
    model = build_user_knn_model(_interactions())

    with pytest.raises(ValueError, match="not present"):
        recommend_user_tracks(model, "missing")
