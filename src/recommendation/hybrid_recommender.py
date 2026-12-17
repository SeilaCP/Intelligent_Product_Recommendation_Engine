from __future__ import annotations

import pandas as pd

from src.lastfm_matching import normalize_match_key
from src.recommendation.collaborative import (
    UserKNNModel,
    recommend_user_tracks,
)
from src.recommendation.recommender import (
    RecommendationData,
    recommend_similar_tracks,
)


HYBRID_RECOMMENDATION_COLUMNS = [
    "track_id",
    "track_name",
    "artists",
    "cluster_id",
    "content_rank",
    "collaborative_rank",
    "content_distance",
    "cf_score",
    "hybrid_score",
]
RECIPROCAL_RANK_OFFSET = 60


def fuse_ranked_recommendations(
    content_recommendations: pd.DataFrame,
    collaborative_recommendations: pd.DataFrame,
    top_n: int = 10,
    content_weight: float = 0.5,
) -> pd.DataFrame:
    if top_n < 1:
        raise ValueError("top_n must be greater than zero.")
    if not 0.0 <= content_weight <= 1.0:
        raise ValueError("content_weight must be between zero and one.")

    def prepare_branch(
        recommendations: pd.DataFrame,
        score_column: str,
        rank_column: str,
        ascending: bool,
    ) -> pd.DataFrame:
        if "track_id" not in recommendations.columns:
            raise ValueError("Each recommendation branch must include track_id.")
        if not recommendations.empty and score_column not in recommendations.columns:
            raise ValueError(
                f"Non-empty recommendation branch is missing {score_column}."
            )
        branch = recommendations.copy()
        branch["track_id"] = branch["track_id"].astype(str)
        if not branch.empty:
            branch = branch.sort_values(
                [score_column, "track_id"],
                ascending=[ascending, True],
                kind="stable",
            )
        branch = branch.drop_duplicates(
            "track_id",
            keep="first",
        )
        branch[rank_column] = range(1, len(branch) + 1)
        columns = ["track_id", rank_column]
        if score_column in branch.columns:
            columns.append(score_column)
        return branch[columns]

    content = prepare_branch(
        content_recommendations,
        "distance",
        "content_rank",
        ascending=True,
    )
    collaborative = prepare_branch(
        collaborative_recommendations,
        "cf_score",
        "collaborative_rank",
        ascending=False,
    )
    fused = content.merge(
        collaborative,
        on="track_id",
        how="outer",
        validate="one_to_one",
    )
    fused["hybrid_score"] = (
        content_weight / (RECIPROCAL_RANK_OFFSET + fused["content_rank"])
    ).fillna(0.0) + (
        (1.0 - content_weight)
        / (RECIPROCAL_RANK_OFFSET + fused["collaborative_rank"])
    ).fillna(0.0)
    fused = fused.rename(columns={"distance": "content_distance"})
    return (
        fused.sort_values(
            ["hybrid_score", "track_id"],
            ascending=[False, True],
            kind="stable",
        )
        .head(top_n)
        .reset_index(drop=True)
    )


def deduplicate_track_variants(
    recommendations: pd.DataFrame,
    catalog: pd.DataFrame,
) -> pd.DataFrame:
    if recommendations.empty:
        return recommendations.copy()
    required_catalog_columns = {"track_id", "track_name", "artists"}
    missing_columns = sorted(required_catalog_columns - set(catalog.columns))
    if missing_columns:
        raise ValueError(f"Missing track catalog columns: {missing_columns}")

    lookup = (
        catalog.loc[:, ["track_id", "track_name", "artists"]]
        .drop_duplicates("track_id")
        .assign(track_id=lambda frame: frame["track_id"].astype(str))
        .set_index("track_id")
    )
    result = recommendations.copy()
    result["track_id"] = result["track_id"].astype(str)
    missing_tracks = sorted(set(result["track_id"]) - set(lookup.index))
    if missing_tracks:
        raise ValueError(
            f"Recommendation IDs are missing from the Spotify catalog: {missing_tracks}"
        )
    result["_track_key"] = result["track_id"].map(lookup["track_name"]).map(
        lambda value: normalize_match_key(value, "track")
    )
    result["_artist_key"] = result["track_id"].map(lookup["artists"]).map(
        lambda value: normalize_match_key(value, "artist")
    )
    return result.drop_duplicates(
        ["_artist_key", "_track_key"],
        keep="first",
    ).drop(columns=["_artist_key", "_track_key"])


def recommend_hybrid(
    user_id: str,
    seed_track_id: str,
    recommendation_data: RecommendationData,
    collaborative_model: UserKNNModel,
    top_n: int = 10,
    content_weight: float = 0.5,
) -> pd.DataFrame:
    if top_n < 1:
        raise ValueError("top_n must be greater than zero.")
    if not 0.0 <= content_weight <= 1.0:
        raise ValueError("content_weight must be between zero and one.")

    user_id = str(user_id)
    training = collaborative_model.training_interactions
    user_history = training.loc[training["user_id"].astype(str).eq(user_id)]
    if user_history.empty:
        raise ValueError(f"User {user_id!r} is not present in the KNN model.")
    seen_track_ids = set(user_history["track_id"].astype(str))
    content_limit = min(
        len(recommendation_data.tracks),
        top_n + len(seen_track_ids),
    )
    content = recommend_similar_tracks(
        str(seed_track_id),
        recommendation_data,
        top_n=max(1, content_limit),
    )
    content = content.loc[
        ~content["track_id"].astype(str).isin(seen_track_ids)
    ].copy()
    collaborative = recommend_user_tracks(
        collaborative_model,
        user_id,
        top_n=top_n,
        exclude_track_ids={str(seed_track_id)},
    )
    fused = fuse_ranked_recommendations(
        content,
        collaborative,
        top_n=top_n,
        content_weight=content_weight,
    )
    if fused.empty:
        return pd.DataFrame(columns=HYBRID_RECOMMENDATION_COLUMNS)

    fused = deduplicate_track_variants(fused, recommendation_data.tracks)
    catalog = recommendation_data.tracks.copy()
    catalog["track_id"] = catalog["track_id"].astype(str)
    return fused.merge(
        catalog[["track_id", "track_name", "artists", "cluster_id"]],
        on="track_id",
        how="left",
        validate="many_to_one",
    ).reindex(columns=HYBRID_RECOMMENDATION_COLUMNS)
