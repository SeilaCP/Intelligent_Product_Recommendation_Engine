from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.data_loader import resolve_project_root


def split_events_chronologically(
    events: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).copy()

    train_parts = []
    validation_parts = []
    test_parts = []
    user_counts = {}

    for user_id, user_frame in frame.groupby("user_id", sort=False):
        user_frame = user_frame.sort_values(
            ["timestamp", "_event_order"],
            kind="stable",
        )
        row_count = len(user_frame)

        if row_count == 1:
            train_count = 1
            validation_count = 0
        elif row_count == 2:
            train_count = 1
            validation_count = 0
        elif row_count >= 3:
            validation_count = max(1, int(row_count * validation_fraction))
            test_count = max(1, int(row_count * (1.0 - train_fraction - validation_fraction)))
            train_count = row_count - validation_count - test_count
        else:
            continue

        if row_count == 2:
            test_count = 1
        else:
            test_count = row_count - train_count - validation_count

        train_end = train_count
        validation_end = train_end + validation_count

        train = user_frame.iloc[:train_end].copy()
        validation = user_frame.iloc[train_end:validation_end].copy()
        test = user_frame.iloc[validation_end:].copy()

        train["split"] = "train"
        validation["split"] = "validation"
        test["split"] = "test"

        train_parts.append(train)
        validation_parts.append(validation)
        test_parts.append(test)
        user_counts[user_id] = {
            "events": row_count,
            "train_events": len(train),
            "validation_events": len(validation),
            "test_events": len(test),
        }

    train = pd.concat(train_parts, ignore_index=True) if train_parts else frame.iloc[:0].copy()
    validation = (
        pd.concat(validation_parts, ignore_index=True)
        if validation_parts
        else frame.iloc[:0].copy()
    )
    test = pd.concat(test_parts, ignore_index=True) if test_parts else frame.iloc[:0].copy()

    report = {
        "train_events": len(train),
        "validation_events": len(validation),
        "test_events": len(test),
        "users": len(user_counts),
        "users_without_validation": sum(
            1 for counts in user_counts.values() if counts["validation_events"] == 0
        ),
        "user_split_counts": user_counts,
    }
    return train, validation, test, report


def aggregate_split_events(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame(
            columns=[
                "user_id",
                "spotify_track_id",
                "play_count",
                "interaction_strength",
                "first_timestamp",
                "last_timestamp",
            ]
        )

    interactions = (
        events.groupby(["user_id", "spotify_track_id"], as_index=False)
        .agg(
            play_count=("timestamp", "size"),
            first_timestamp=("timestamp", "min"),
            last_timestamp=("timestamp", "max"),
        )
    )
    interactions["interaction_strength"] = np.log1p(interactions["play_count"])
    return interactions


def attach_indexes(
    interactions: pd.DataFrame,
    user_mapping: pd.DataFrame,
    track_mapping: pd.DataFrame,
) -> pd.DataFrame:
    indexed = interactions.merge(user_mapping, on="user_id", how="left")
    indexed = indexed.merge(
        track_mapping,
        on="spotify_track_id",
        how="left",
        validate="many_to_one",
    )
    if indexed[["user_index", "track_index"]].isna().any().any():
        raise ValueError("An interaction is missing its user or track index")
    return indexed[
        [
            "user_index",
            "track_index",
            "user_id",
            "spotify_track_id",
            "play_count",
            "interaction_strength",
            "first_timestamp",
            "last_timestamp",
        ]
    ].sort_values(["user_index", "last_timestamp", "track_index"])


def build_user_item_matrix(
    train: pd.DataFrame,
    user_count: int,
    track_count: int,
) -> sparse.csr_matrix:
    matrix = sparse.csr_matrix(
        (
            train["interaction_strength"].astype(float),
            (
                train["user_index"].astype(int),
                train["track_index"].astype(int),
            ),
        ),
        shape=(user_count, track_count),
        dtype=float,
    )
    return matrix.tocsr()


def run() -> dict:
    project_root = resolve_project_root()
    processed_dir = project_root / "data" / "processed"

    raw_lastfm_path = project_root / "data" / "spotify" / "clean_lastfm.csv"
    events = pd.read_csv(
        raw_lastfm_path,
        usecols=["user_id", "timestamp", "musicbrainz_track_id"],
    )
    resolved_mapping = pd.read_csv(
        interim_dir / "track_mapping_resolved.csv",
        usecols=["musicbrainz_track_id", "spotify_track_id"],
    )
    interim_dir = project_root / "data" / "interim"
    user_mapping = pd.read_csv(processed_dir / "user_mapping.csv")
    track_mapping = pd.read_csv(processed_dir / "track_indices.csv")
    item_matrix = sparse.load_npz(processed_dir / "item_feature_matrix.npz")

    events["timestamp"] = pd.to_datetime(events["timestamp"], errors="coerce")
    events = events.dropna(subset=["timestamp"])
    events["_event_order"] = range(len(events))
    events = events.merge(
        resolved_mapping.drop_duplicates("musicbrainz_track_id"),
        on="musicbrainz_track_id",
        how="inner",
        validate="many_to_one",
    )
    events = events.merge(
        user_mapping[["user_id", "user_index"]],
        on="user_id",
        how="inner",
        validate="many_to_one",
    )
    events = events.merge(
        track_mapping[["spotify_track_id", "track_index"]],
        on="spotify_track_id",
        how="inner",
        validate="many_to_one",
    )

    expected_item_shape = (len(track_mapping), item_matrix.shape[1])
    if item_matrix.shape != expected_item_shape:
        raise ValueError(
            f"Item matrix shape {item_matrix.shape} does not match "
            f"track catalog shape {expected_item_shape}"
        )

    train_events, validation_events, test_events, split_report = (
        split_events_chronologically(events)
    )
    train = attach_indexes(
        aggregate_split_events(train_events),
        user_mapping,
        track_mapping,
    )
    validation = attach_indexes(
        aggregate_split_events(validation_events),
        user_mapping,
        track_mapping,
    )
    test = attach_indexes(
        aggregate_split_events(test_events),
        user_mapping,
        track_mapping,
    )
    train["split"] = "train"
    validation["split"] = "validation"
    test["split"] = "test"

    train_matrix = build_user_item_matrix(
        train,
        len(user_mapping),
        len(track_mapping),
    )

    train_track_indexes = set(train["track_index"].astype(int))
    train_tracks_by_user = train.groupby("user_id")["spotify_track_id"].agg(set)
    train_track_set = set(train["spotify_track_id"])

    def build_evaluation_set(holdout: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        if holdout.empty:
            return holdout.copy(), {"new_to_user_rows": 0, "training_catalog_rows": 0}
        new_to_user = ~holdout.apply(
            lambda row: row["spotify_track_id"] in train_tracks_by_user.get(
                row["user_id"], set()
            ),
            axis=1,
        )
        known_to_catalog = holdout["track_index"].astype(int).isin(train_track_indexes)
        eligible = holdout[new_to_user & known_to_catalog].copy()
        return eligible, {
            "holdout_interaction_rows": len(holdout),
            "new_to_user_rows": int(new_to_user.sum()),
            "training_catalog_rows": int(known_to_catalog.sum()),
            "eligible_rows": len(eligible),
        }

    validation_eval, validation_eval_report = build_evaluation_set(validation)
    test_eval, test_eval_report = build_evaluation_set(test)

    train.to_csv(processed_dir / "train_interactions.csv", index=False)
    validation.to_csv(processed_dir / "validation_interactions.csv", index=False)
    test.to_csv(processed_dir / "test_interactions.csv", index=False)
    validation_eval.to_csv(
        processed_dir / "validation_evaluation_interactions.csv",
        index=False,
    )
    test_eval.to_csv(processed_dir / "test_evaluation_interactions.csv", index=False)
    sparse.save_npz(processed_dir / "train_user_item_matrix.npz", train_matrix)

    validation_cold = int((~validation["spotify_track_id"].isin(train_track_set)).sum())
    test_cold = int((~test["spotify_track_id"].isin(train_track_set)).sum())

    chronological_violations = 0
    for holdout_events in (validation_events, test_events):
        earliest_holdout = holdout_events.groupby("user_id")["timestamp"].min()
        latest_train = train_events.groupby("user_id")["timestamp"].max()
        aligned_train = latest_train.reindex(earliest_holdout.index)
        chronological_violations += int((earliest_holdout < aligned_train).sum())

    train_pairs = set(zip(train["user_id"], train["spotify_track_id"]))
    validation_pairs = set(zip(validation["user_id"], validation["spotify_track_id"]))
    test_pairs = set(zip(test["user_id"], test["spotify_track_id"]))
    repeated_pairs = {
        "train_validation": len(train_pairs & validation_pairs),
        "train_test": len(train_pairs & test_pairs),
        "validation_test": len(validation_pairs & test_pairs),
    }

    report = {
        "protocol": (
            "Chronological per-user split of mapped raw listening events, "
            "then aggregate within each split"
        ),
        "split_fraction": {
            "train": 0.70,
            "validation": 0.15,
            "test": 0.15,
        },
        "matched_raw_events": len(events),
        "train_event_count": len(train_events),
        "validation_event_count": len(validation_events),
        "test_event_count": len(test_events),
        "train_interaction_rows": len(train),
        "validation_interaction_rows": len(validation),
        "test_interaction_rows": len(test),
        "validation_evaluation_rows": len(validation_eval),
        "test_evaluation_rows": len(test_eval),
        "validation_evaluation": validation_eval_report,
        "test_evaluation": test_eval_report,
        "cold_start_validation_rows": validation_cold,
        "cold_start_test_rows": test_cold,
        "user_count": len(user_mapping),
        "track_catalog_size": len(track_mapping),
        "train_matrix_shape": list(train_matrix.shape),
        "train_matrix_nnz": int(train_matrix.nnz),
        "item_matrix_shape": list(item_matrix.shape),
        "repeated_user_track_pairs_across_splits": repeated_pairs,
        "user_split_counts": split_report["user_split_counts"],
        "chronological_boundary_violations": chronological_violations,
        "assumptions": [
            "Missing interactions are unknown, not negative feedback.",
            "Raw mapped listening events are split by timestamp before user-track aggregation.",
            "Validation and test relevance includes only tracks new to that user after the training cutoff.",
            "Unobserved tracks remain eligible in the consistent candidate catalog.",
            "Holdout tracks absent from the training-observed candidate catalog are excluded from collaborative ranking relevance and reported as cold-start rows.",
        ],
    }

    with (processed_dir / "phase7_preparation_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 7 data preparation")
    return parser.parse_args()


if __name__ == "__main__":
    parse_args()
    print(json.dumps(run(), indent=2, ensure_ascii=False))
