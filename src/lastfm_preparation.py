from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT, PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR


REQUIRED_COLUMNS = {
    "user",
    "artist_name",
    "track_name",
    "artist_key",
    "track_key",
}
SUSPICIOUS_COLUMN = "user_suspicious"
DEFAULT_INPUT_PATH = RAW_DATA_DIR / "spotify" / "lastfm_clean.csv"
DEFAULT_INTERACTIONS_PATH = PROCESSED_DATA_DIR / "lastfm_user_track_counts.csv"
DEFAULT_REPORT_PATH = REPORTS_DIR / "lastfm_preparation.json"


def _boolean_flags(values: pd.Series) -> pd.Series:
    def parse(value: object) -> bool:
        if pd.isna(value):
            return False
        if isinstance(value, bool):
            return value
        normalized = str(value).strip().casefold()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no", ""}:
            return False
        raise ValueError(f"Unrecognized {SUSPICIOUS_COLUMN} value: {value!r}")

    return values.map(parse).astype(bool)


def aggregate_user_track_plays(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    missing_columns = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing required Last.fm columns: {missing_columns}")
    if frame.empty:
        raise ValueError("The Last.fm listening-history dataset is empty.")

    source = frame.copy()
    source["user_id"] = source["user"].astype("string").str.strip()
    for column in ("artist_key", "track_key"):
        source[column] = source[column].astype("string").str.strip().str.casefold()

    identity_columns = (
        "user_id",
        "artist_name",
        "track_name",
        "artist_key",
        "track_key",
    )
    invalid_identity = source[list(identity_columns)].isna().any(axis=1)
    for column in identity_columns:
        invalid_identity |= source[column].eq("").fillna(False)
    if invalid_identity.any():
        raise ValueError(
            f"Found {int(invalid_identity.sum())} listening rows without user or track identity."
        )

    source["user_suspicious"] = (
        _boolean_flags(source[SUSPICIOUS_COLUMN])
        if SUSPICIOUS_COLUMN in source.columns
        else False
    )
    input_rows = len(source)
    duplicate_events_removed = 0
    if "played_at" in source.columns:
        missing_timestamps = source["played_at"].isna() | source["played_at"].astype(
            "string"
        ).str.strip().eq("")
        if missing_timestamps.any():
            raise ValueError(
                f"Found {int(missing_timestamps.sum())} listening rows without played_at."
            )
        event_columns = ["user_id", "artist_key", "track_key", "played_at"]
        duplicate_events_removed = int(source.duplicated(event_columns).sum())
        source = source.drop_duplicates(subset=event_columns, keep="first")

    interactions = (
        source.groupby(
            ["user_id", "artist_key", "track_key"],
            sort=True,
            as_index=False,
        )
        .agg(
            artist_name=("artist_name", "first"),
            track_name=("track_name", "first"),
            play_count=("user_id", "size"),
            user_suspicious=("user_suspicious", "max"),
        )
    )
    total_users = int(interactions["user_id"].nunique())
    unique_tracks = int(interactions[["artist_key", "track_key"]].drop_duplicates().shape[0])
    user_track_pairs = len(interactions)
    possible_pairs = total_users * unique_tracks
    report: dict[str, int | float] = {
        "input_scrobbles": input_rows,
        "duplicate_events_removed": duplicate_events_removed,
        "aggregated_scrobbles": int(interactions["play_count"].sum()),
        "unique_users": total_users,
        "unique_tracks": unique_tracks,
        "user_track_pairs": user_track_pairs,
        "interaction_sparsity": (
            1.0 - user_track_pairs / possible_pairs if possible_pairs else 0.0
        ),
        "suspicious_users_retained": int(
            interactions.loc[interactions["user_suspicious"], "user_id"].nunique()
        ),
        "suspicious_scrobbles_retained": int(
            source.loc[source["user_suspicious"]].shape[0]
        ),
    }
    return interactions, report


def run(
    input_path: Path = DEFAULT_INPUT_PATH,
    interactions_path: Path = DEFAULT_INTERACTIONS_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, object]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Last.fm input file not found: {input_path}")

    frame = pd.read_csv(input_path, low_memory=False)
    interactions, summary = aggregate_user_track_plays(frame)
    interactions_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    interactions.to_csv(interactions_path, index=False)

    report: dict[str, object] = {
        "source_file": str(input_path),
        "dataset_scope": "provided_clean_listening_history",
        "suspicious_user_policy": "retained_and_flagged",
        **summary,
        "output_file": str(interactions_path),
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_file"] = str(report_path)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate Last.fm listening history into user-track play counts."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_INTERACTIONS_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    print(
        json.dumps(
            run(
                input_path=arguments.input,
                interactions_path=arguments.output,
                report_path=arguments.report,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )
