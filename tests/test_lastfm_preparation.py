from __future__ import annotations

import pandas as pd
import pytest

from src.config import RAW_DATA_DIR
from src.lastfm_preparation import DEFAULT_INPUT_PATH, aggregate_user_track_plays


def test_default_input_path_uses_supplied_lastfm_dataset() -> None:
    assert DEFAULT_INPUT_PATH == RAW_DATA_DIR / "spotify" / "lastfm_clean.csv"


def _scrobbles() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "user": "listener-a",
                "artist_name": "Björk",
                "track_name": "Army of Me",
                "artist_key": "bjork",
                "track_key": "army of me",
                "played_at": "2026-01-01T10:00:00Z",
                "user_suspicious": False,
            },
            {
                "user": "listener-a",
                "artist_name": "Björk",
                "track_name": "Army of Me",
                "artist_key": "bjork",
                "track_key": "army of me",
                "played_at": "2026-01-02T10:00:00Z",
                "user_suspicious": False,
            },
            {
                "user": "listener-a",
                "artist_name": "Björk",
                "track_name": "Army of Me",
                "artist_key": "bjork",
                "track_key": "army of me",
                "played_at": "2026-01-02T10:00:00Z",
                "user_suspicious": False,
            },
            {
                "user": "listener-b",
                "artist_name": "Radiohead",
                "track_name": "Creep",
                "artist_key": "radiohead",
                "track_key": "creep",
                "played_at": "2026-01-03T10:00:00Z",
                "user_suspicious": True,
            },
        ]
    )


def test_aggregates_scrobbles_and_removes_duplicate_events() -> None:
    interactions, report = aggregate_user_track_plays(_scrobbles())

    bjork = interactions.loc[interactions["artist_key"].eq("bjork")].iloc[0]
    assert bjork["play_count"] == 2
    assert not bool(bjork["user_suspicious"])
    assert interactions["play_count"].sum() == 3
    assert report["input_scrobbles"] == 4
    assert report["duplicate_events_removed"] == 1
    assert report["unique_users"] == 2
    assert report["unique_tracks"] == 2
    assert report["user_track_pairs"] == 2
    assert report["suspicious_users_retained"] == 1
    assert report["suspicious_scrobbles_retained"] == 1


def test_requires_user_and_normalized_track_identity() -> None:
    frame = _scrobbles().drop(columns="track_key")

    with pytest.raises(ValueError, match="Missing required Last.fm columns"):
        aggregate_user_track_plays(frame)


def test_rejects_rows_with_empty_track_keys() -> None:
    frame = _scrobbles()
    frame.loc[0, "track_key"] = " "

    with pytest.raises(ValueError, match="without user or track identity"):
        aggregate_user_track_plays(frame)
