from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd


LASTFM_COLUMNS = [
    "artist_index",
    "track_index",
    "user_id",
    "timestamp",
    "musicbrainz_artist_id",
    "artist_name",
    "musicbrainz_track_id",
    "track_name",
    "gender",
    "country",
    "signup_date",
]

SPOTIFY_COLUMNS = [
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


def resolve_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_lastfm(path: Path | None = None) -> pd.DataFrame:
    project_root = resolve_project_root()
    data_path = path or project_root / "data" / "raw" / "lastfm" / "clean_lastfm.csv"
    frame = pd.read_csv(data_path)
    missing = set(LASTFM_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing Last.fm columns: {sorted(missing)}")
    return frame


def load_spotify(path: Path | None = None) -> pd.DataFrame:
    project_root = resolve_project_root()
    data_path = path or project_root / "data" / "raw" / "spotify" / "clean_track.csv"
    frame = pd.read_csv(data_path)
    missing = set(SPOTIFY_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing Spotify columns: {sorted(missing)}")
    return frame


def build_data_dictionary(frame: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    rows = []
    for column in frame.columns:
        series = frame[column]
        rows.append(
            {
                "dataset": dataset_name,
                "column": column,
                "dtype": str(series.dtype),
                "missing_count": int(series.isna().sum()),
                "missing_percent": round(float(series.isna().mean() * 100), 4),
                "unique_count": int(series.nunique(dropna=True)),
                "sample_values": ", ".join(
                    str(value) for value in series.dropna().drop_duplicates().head(3).tolist()
                ),
            }
        )
    return pd.DataFrame(rows)


def save_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
