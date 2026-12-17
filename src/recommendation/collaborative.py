from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class UserKNNModel:
    user_ids: tuple[str, ...]
    track_ids: tuple[str, ...]
    user_item_matrix: csr_matrix
    similarity_matrix: np.ndarray
    training_interactions: pd.DataFrame
    neighbor_count: int
    excluded_suspicious_users: tuple[str, ...]


def _parse_boolean(value: object) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().casefold()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no", ""}:
        return False
    raise ValueError(f"Unrecognized user_suspicious value: {value!r}")


def build_user_knn_model(
    interactions: pd.DataFrame,
    neighbor_count: int = 20,
    exclude_suspicious: bool = True,
) -> UserKNNModel:
    required_columns = {"play_count", "track_id", "user_id"}
    missing_columns = sorted(required_columns - set(interactions.columns))
    if missing_columns:
        raise ValueError(f"Missing collaborative-filtering columns: {missing_columns}")
    if neighbor_count < 1:
        raise ValueError("neighbor_count must be greater than zero.")
    if interactions.empty:
        raise ValueError("Collaborative filtering requires interaction rows.")

    source = interactions.copy()
    source["user_id"] = source["user_id"].astype("string").str.strip()
    source["track_id"] = source["track_id"].astype("string").str.strip()
    source["play_count"] = pd.to_numeric(source["play_count"], errors="coerce")
    invalid = (
        source[["user_id", "track_id", "play_count"]].isna().any(axis=1)
        | source["user_id"].eq("").fillna(False)
        | source["track_id"].eq("").fillna(False)
        | ~np.isfinite(source["play_count"])
        | source["play_count"].le(0)
    )
    if invalid.any():
        raise ValueError(
            f"Found {int(invalid.sum())} interactions with invalid user, track, or play count."
        )
    source["user_suspicious"] = (
        source["user_suspicious"].map(_parse_boolean)
        if "user_suspicious" in source.columns
        else False
    )
    suspicious_users = tuple(
        sorted(source.loc[source["user_suspicious"], "user_id"].astype(str).unique())
    )
    if exclude_suspicious and suspicious_users:
        source = source.loc[~source["user_id"].isin(suspicious_users)].copy()

    training = (
        source.groupby(["user_id", "track_id"], as_index=False, sort=True)
        .agg(
            play_count=("play_count", "sum"),
            user_suspicious=("user_suspicious", "max"),
        )
    )
    if training.empty:
        raise ValueError("No eligible interactions remain after filtering users.")
    users = tuple(sorted(training["user_id"].astype(str).unique()))
    tracks = tuple(sorted(training["track_id"].astype(str).unique()))
    if len(users) < 2:
        raise ValueError("User-based KNN requires at least two eligible users.")

    user_positions = {user_id: position for position, user_id in enumerate(users)}
    track_positions = {track_id: position for position, track_id in enumerate(tracks)}
    row_indices = training["user_id"].map(user_positions).to_numpy(dtype=np.int64)
    column_indices = training["track_id"].map(track_positions).to_numpy(dtype=np.int64)
    play_weights = np.log1p(training["play_count"].to_numpy(dtype=np.float64))
    user_item_matrix = csr_matrix(
        (play_weights, (row_indices, column_indices)),
        shape=(len(users), len(tracks)),
        dtype=np.float64,
    )
    similarities = cosine_similarity(user_item_matrix, dense_output=True)

    return UserKNNModel(
        user_ids=users,
        track_ids=tracks,
        user_item_matrix=user_item_matrix,
        similarity_matrix=similarities,
        training_interactions=training.reset_index(drop=True),
        neighbor_count=min(neighbor_count, len(users) - 1),
        excluded_suspicious_users=suspicious_users if exclude_suspicious else (),
    )


def recommend_user_tracks(
    model: UserKNNModel,
    user_id: str,
    top_n: int = 10,
    exclude_track_ids: set[str] | None = None,
) -> pd.DataFrame:
    if top_n < 1:
        raise ValueError("top_n must be greater than zero.")
    user_id = str(user_id)
    user_positions = {value: index for index, value in enumerate(model.user_ids)}
    if user_id not in user_positions:
        raise ValueError(f"User {user_id!r} is not present in the KNN model.")

    user_position = user_positions[user_id]
    similarities = model.similarity_matrix[user_position]
    neighbor_positions = [
        index
        for index in range(len(model.user_ids))
        if index != user_position and similarities[index] > 0
    ]
    neighbor_positions.sort(
        key=lambda index: (-similarities[index], model.user_ids[index])
    )
    neighbor_positions = neighbor_positions[: model.neighbor_count]
    if not neighbor_positions:
        return pd.DataFrame(columns=["track_id", "cf_score"])

    neighbor_weights = similarities[neighbor_positions]
    neighbor_matrix = model.user_item_matrix[neighbor_positions]
    scores = np.asarray(neighbor_matrix.T.dot(neighbor_weights)).ravel()
    scores /= float(neighbor_weights.sum())

    seen_positions = model.user_item_matrix.getrow(user_position).indices
    excluded_ids = {model.track_ids[index] for index in seen_positions}
    if exclude_track_ids:
        excluded_ids.update(str(track_id) for track_id in exclude_track_ids)
    for position, track_id in enumerate(model.track_ids):
        if track_id in excluded_ids:
            scores[position] = 0.0

    candidate_positions = np.flatnonzero(scores > 0)
    candidate_positions = sorted(
        candidate_positions,
        key=lambda index: (-scores[index], model.track_ids[index]),
    )[:top_n]
    return pd.DataFrame(
        {
            "track_id": [model.track_ids[index] for index in candidate_positions],
            "cf_score": [float(scores[index]) for index in candidate_positions],
        }
    )


def save_user_knn_model(model: UserKNNModel, path: Path) -> None:
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_user_knn_model(path: Path) -> UserKNNModel:
    import joblib

    if not path.is_file():
        raise FileNotFoundError(f"User KNN model not found: {path}")
    model = joblib.load(path)
    if not isinstance(model, UserKNNModel):
        raise ValueError(f"Saved artifact is not a UserKNNModel: {path}")
    return model
