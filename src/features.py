from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import StandardScaler

from src.data_loader import resolve_project_root


AUDIO_COLUMNS = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "tempo",
    "loudness",
    "duration_ms",
]


def resolve_mapping(mapping: pd.DataFrame) -> pd.DataFrame:
    resolved = mapping[mapping["ambiguous"] == False].copy()
    resolved = (
        resolved.sort_values(
            ["musicbrainz_track_id", "match_confidence", "spotify_track_id"],
            ascending=[True, False, True],
        )
        .drop_duplicates(subset=["musicbrainz_track_id"], keep="first")
    )
    return resolved[
        [
            "musicbrainz_track_id",
            "spotify_track_id",
            "match_type",
            "match_confidence",
        ]
    ]


def build_interactions(
    lastfm: pd.DataFrame,
    resolved_mapping: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    matched = lastfm.merge(
        resolved_mapping,
        on="musicbrainz_track_id",
        how="inner",
    )

    interactions = (
        matched.groupby(["user_id", "spotify_track_id"], as_index=False)
        .agg(
            play_count=("musicbrainz_track_id", "size"),
            first_timestamp=("timestamp", "min"),
            last_timestamp=("timestamp", "max"),
        )
    )
    interactions["interaction_strength"] = np.log1p(interactions["play_count"])

    user_ids = sorted(interactions["user_id"].unique())
    track_ids = sorted(interactions["spotify_track_id"].unique())
    user_mapping = pd.DataFrame(
        {"user_id": user_ids, "user_index": range(len(user_ids))}
    )
    track_mapping = pd.DataFrame(
        {"spotify_track_id": track_ids, "track_index": range(len(track_ids))}
    )

    interactions = interactions.merge(user_mapping, on="user_id", how="left")
    interactions = interactions.merge(track_mapping, on="spotify_track_id", how="left")
    interactions = interactions[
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
    ].sort_values(["user_index", "track_index"])

    return interactions, user_mapping, track_mapping


def build_item_features(
    spotify: pd.DataFrame,
    track_mapping: pd.DataFrame,
) -> tuple[pd.DataFrame, sparse.csr_matrix, list[str], dict]:
    catalog = spotify[["track_id"] + AUDIO_COLUMNS + ["track_genre"]].copy()
    catalog = catalog.drop_duplicates(subset=["track_id"])
    catalog = track_mapping.merge(
        catalog,
        left_on="spotify_track_id",
        right_on="track_id",
        how="left",
    )
    catalog = catalog.dropna(subset=AUDIO_COLUMNS)

    numeric = catalog[AUDIO_COLUMNS].astype(float)
    numeric_scaled = StandardScaler().fit_transform(numeric)

    genre_sets = catalog["track_genre"].fillna("").map(
        lambda value: sorted({genre.strip() for genre in str(value).split("|") if genre.strip()})
    )
    genre_names = sorted({genre for genres in genre_sets for genre in genres})
    genre_index = {genre: index for index, genre in enumerate(genre_names)}

    rows = []
    columns = []
    data = []
    for row_index, genres in enumerate(genre_sets):
        for genre in genres:
            rows.append(row_index)
            columns.append(genre_index[genre])
            data.append(1.0)

    genre_matrix = sparse.csr_matrix(
        (data, (rows, columns)),
        shape=(len(catalog), len(genre_names)),
        dtype=np.float64,
    )
    numeric_matrix = sparse.csr_matrix(numeric_scaled)
    item_matrix = sparse.hstack([numeric_matrix, genre_matrix], format="csr")

    feature_names = [f"scaled_{column}" for column in AUDIO_COLUMNS] + [
        f"genre_{genre}" for genre in genre_names
    ]
    catalog_features = catalog[
        ["track_index", "spotify_track_id", "track_id"] + AUDIO_COLUMNS + ["track_genre"]
    ].copy()

    metadata = {
        "numeric_features": AUDIO_COLUMNS,
        "genre_feature_count": len(genre_names),
        "item_feature_count": len(feature_names),
        "track_count": len(catalog),
        "feature_names": feature_names,
    }
    return catalog_features, item_matrix, feature_names, metadata


def run() -> dict:
    project_root = resolve_project_root()
    processed_dir = project_root / "data" / "processed"
    interim_dir = project_root / "data" / "interim"
    lastfm = pd.read_csv(interim_dir / "clean_lastfm.csv")
    spotify = pd.read_csv(interim_dir / "clean_track.csv")
    mapping = pd.read_csv(interim_dir / "track_mapping.csv")

    resolved_mapping = resolve_mapping(mapping)
    interactions, user_mapping, track_mapping = build_interactions(
        lastfm,
        resolved_mapping,
    )
    catalog_features, item_matrix, feature_names, item_metadata = build_item_features(
        spotify,
        track_mapping,
    )

    resolved_mapping.to_csv(interim_dir / "track_mapping_resolved.csv", index=False)
    interactions.to_csv(processed_dir / "interactions.csv", index=False)
    user_mapping.to_csv(processed_dir / "user_mapping.csv", index=False)
    track_mapping.to_csv(processed_dir / "track_indices.csv", index=False)
    catalog_features.to_csv(processed_dir / "item_features.csv", index=False)
    sparse.save_npz(processed_dir / "item_feature_matrix.npz", item_matrix)

    with (processed_dir / "item_feature_names.json").open("w", encoding="utf-8") as handle:
        json.dump(feature_names, handle, indent=2, ensure_ascii=False)

    report = {
        "resolved_mbid_mapping_count": len(resolved_mapping),
        "interaction_row_count": len(interactions),
        "unique_users": len(user_mapping),
        "unique_mapped_tracks": len(track_mapping),
        "total_play_count": int(interactions["play_count"].sum()),
        "item_feature_shape": list(item_matrix.shape),
        "item_feature_metadata": item_metadata,
        "interaction_strength": {
            "minimum": round(float(interactions["interaction_strength"].min()), 4),
            "median": round(float(interactions["interaction_strength"].median()), 4),
            "maximum": round(float(interactions["interaction_strength"].max()), 4),
        },
    }
    with (processed_dir / "phase5_feature_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 5 feature engineering")
    return parser.parse_args()


if __name__ == "__main__":
    parse_args()
    print(json.dumps(run(), indent=2, ensure_ascii=False))
