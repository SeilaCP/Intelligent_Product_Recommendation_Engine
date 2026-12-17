from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

import pandas as pd

from src.data_loader import resolve_project_root


LASTFM_REQUIRED = [
    "artist_index",
    "track_index",
    "user_id",
    "timestamp",
    "musicbrainz_artist_id",
    "artist_name",
    "musicbrainz_track_id",
    "track_name",
]

SPOTIFY_REQUIRED = [
    "track_id",
    "artists",
    "album_name",
    "track_name",
    "popularity",
    "duration_ms",
    "explicit",
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "time_signature",
    "track_genre",
]

UNIT_INTERVAL_COLUMNS = [
    "danceability",
    "energy",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
]


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    return " ".join(text.strip().split())


def clean_lastfm(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    missing_columns = sorted(set(LASTFM_REQUIRED) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing Last.fm columns: {missing_columns}")

    original_rows = len(frame)
    cleaned = frame.copy()
    cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"], errors="coerce")
    if "signup_date" in cleaned.columns:
        cleaned["signup_date"] = pd.to_datetime(cleaned["signup_date"], errors="coerce")

    invalid_timestamp = int(cleaned["timestamp"].isna().sum())
    cleaned = cleaned.dropna(subset=LASTFM_REQUIRED)
    cleaned = cleaned.drop_duplicates()

    cleaned["artist_name_clean"] = cleaned["artist_name"].map(normalize_text)
    cleaned["track_name_clean"] = cleaned["track_name"].map(normalize_text)
    cleaned["artist_match_key"] = cleaned["artist_name_clean"].str.lower()
    cleaned["track_match_key"] = cleaned["track_name_clean"].str.lower()

    blank_name_rows = int(
        ((cleaned["artist_name_clean"] == "") | (cleaned["track_name_clean"] == "")).sum()
    )
    cleaned = cleaned[
        (cleaned["artist_name_clean"] != "") & (cleaned["track_name_clean"] != "")
    ].copy()

    report = {
        "original_rows": original_rows,
        "remaining_rows": len(cleaned),
        "removed_rows": original_rows - len(cleaned),
        "invalid_timestamp_rows": invalid_timestamp,
        "blank_name_rows": blank_name_rows,
        "exact_duplicate_rows_removed": original_rows - len(frame.drop_duplicates()),
        "unique_users": int(cleaned["user_id"].nunique()),
        "unique_artist_names": int(cleaned["artist_name_clean"].nunique()),
        "unique_track_names": int(cleaned["track_name_clean"].nunique()),
        "timestamp_min": str(cleaned["timestamp"].min()),
        "timestamp_max": str(cleaned["timestamp"].max()),
    }
    return cleaned, report


def clean_spotify(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    missing_columns = sorted(set(SPOTIFY_REQUIRED) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing Spotify columns: {missing_columns}")

    original_rows = len(frame)
    cleaned = frame.copy()

    for column in ["artists", "album_name", "track_name", "track_genre"]:
        cleaned[column] = cleaned[column].map(normalize_text)

    exact_duplicates = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates()
    cleaned = cleaned.dropna(subset=SPOTIFY_REQUIRED)

    invalid_unit_count = sum(
        int(((cleaned[column] < 0) | (cleaned[column] > 1)).sum())
        for column in UNIT_INTERVAL_COLUMNS
    )
    cleaned = cleaned[
        ~pd.concat(
            [(cleaned[column] < 0) | (cleaned[column] > 1) for column in UNIT_INTERVAL_COLUMNS],
            axis=1,
        ).any(axis=1)
    ].copy()

    invalid_popularity = int(
        ((cleaned["popularity"] < 0) | (cleaned["popularity"] > 100)).sum()
    )
    invalid_duration = int((cleaned["duration_ms"] <= 0).sum())
    cleaned = cleaned[
        (cleaned["popularity"] >= 0)
        & (cleaned["popularity"] <= 100)
        & (cleaned["duration_ms"] > 0)
    ].copy()

    duplicate_track_id_rows = int(cleaned.duplicated(subset=["track_id"], keep=False).sum())

    identifier_columns = [
        column
        for column in cleaned.columns
        if column not in {"track_genre", "track_id"}
    ]
    aggregated = (
        cleaned.groupby("track_id", sort=False, as_index=False)
        .agg(
            {
                **{column: "first" for column in identifier_columns},
                "track_genre": lambda values: "|".join(
                    sorted({normalize_text(value) for value in values if normalize_text(value)})
                ),
            }
        )
    )

    aggregated["artists_clean"] = aggregated["artists"].map(normalize_text)
    aggregated["track_name_clean"] = aggregated["track_name"].map(normalize_text)
    aggregated["artist_match_key"] = aggregated["artists_clean"].str.lower()
    aggregated["track_match_key"] = aggregated["track_name_clean"].str.lower()

    report = {
        "original_rows": original_rows,
        "remaining_rows": len(aggregated),
        "removed_rows": original_rows - len(aggregated),
        "exact_duplicate_rows_removed": exact_duplicates,
        "duplicate_track_id_rows_before_aggregation": duplicate_track_id_rows,
        "unique_track_ids": int(aggregated["track_id"].nunique()),
        "invalid_unit_interval_values_removed": invalid_unit_count,
        "invalid_popularity_rows_removed": invalid_popularity,
        "invalid_duration_rows_removed": invalid_duration,
        "unique_genre_labels": int(
            aggregated["track_genre"].str.split("|").explode().nunique()
        ),
        "multi_genre_track_count": int(
            aggregated["track_genre"].str.contains("\\|", regex=True).sum()
        ),
    }
    return aggregated, report


def run(lastfm_path: Path | None = None, spotify_path: Path | None = None) -> dict:
    project_root = resolve_project_root()
    lastfm_path = lastfm_path or project_root / "data" / "raw" / "lastfm" / "clean_lastfm.csv"
    spotify_path = spotify_path or project_root / "data" / "raw" / "spotify" / "clean_track.csv"
    interim_dir = project_root / "data" / "interim"
    interim_dir.mkdir(parents=True, exist_ok=True)

    lastfm = pd.read_csv(lastfm_path)
    spotify = pd.read_csv(spotify_path)

    cleaned_lastfm, lastfm_report = clean_lastfm(lastfm)
    cleaned_spotify, spotify_report = clean_spotify(spotify)

    cleaned_lastfm.to_csv(interim_dir / "clean_lastfm.csv", index=False)
    cleaned_spotify.to_csv(interim_dir / "clean_track.csv", index=False)

    report = {
        "lastfm": lastfm_report,
        "spotify": spotify_report,
    }
    with (interim_dir / "phase3_cleaning_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 3 data cleaning")
    parser.add_argument("--lastfm", type=Path, default=None)
    parser.add_argument("--spotify", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    print(json.dumps(run(arguments.lastfm, arguments.spotify), indent=2, ensure_ascii=False))
