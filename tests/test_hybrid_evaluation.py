from __future__ import annotations

import pandas as pd

from src.recommendation.evaluation import leave_one_out_split


def test_holdout_is_disjoint_and_flagged_users_are_excluded() -> None:
    interactions = pd.DataFrame(
        [
            {"user_id": user, "track_id": track, "user_suspicious": False}
            for user in ("alice", "bob", "carol")
            for track in ("one", "two", "three", "four")
        ]
        + [
            {"user_id": "bot", "track_id": track, "user_suspicious": True}
            for track in ("one", "two", "three")
        ]
    )

    train, test = leave_one_out_split(
        interactions,
        random_state=10,
        test_fraction=0.25,
    )

    train_pairs = set(zip(train["user_id"], train["track_id"]))
    test_pairs = set(zip(test["user_id"], test["track_id"]))
    assert not train_pairs.intersection(test_pairs)
    assert "bot" not in set(train["user_id"]) | set(test["user_id"])
    assert set(test["user_id"]) == {"alice", "bob", "carol"}
