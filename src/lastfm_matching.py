from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DATA_DIR, REPORTS_DIR


DEFAULT_INTERACTIONS_PATH = PROCESSED_DATA_DIR / "lastfm_user_track_counts.csv"
DEFAULT_SPOTIFY_PATH = PROCESSED_DATA_DIR / "clean_track_clustered.csv"
DEFAULT_MAPPING_PATH = PROCESSED_DATA_DIR / "lastfm_spotify_track_mapping.csv"
DEFAULT_MATCHED_INTERACTIONS_PATH = (
    PROCESSED_DATA_DIR / "lastfm_user_track_spotify.csv"
)
DEFAULT_REPORT_PATH = REPORTS_DIR / "lastfm_matching.json"

_PUNCTUATION_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)
_FEATURED_ARTIST = re.compile(
    r"\s*[\(\[]\s*(?:feat\.?|featuring|ft\.?|with)\s+[^\)\]]*[\)\]]",
    re.IGNORECASE,
)
_TRACK_SUFFIX = re.compile(
    r"\s*[\(\[\-]\s*(?:\d{4}\s+)?(?:digital\s+)?"
    r"(?:remaster(?:ed)?|mono|stereo|radio edit|single version|album version)"
    r"(?:\s+version)?(?:\s+\d{4})?\s*[\)\]]?\s*$",
    re.IGNORECASE,
)
_REQUIRED_INTERACTION_COLUMNS = {
    "artist_key",
    "artist_name",
    "track_key",
    "track_name",
    "user_id",
    "play_count",
}
_REQUIRED_SPOTIFY_COLUMNS = {"artists", "track_id", "track_name"}


def normalize_match_key(value: object, kind: str) -> str:
    if kind not in {"artist", "track"}:
        raise ValueError("kind must be either 'artist' or 'track'.")
    if pd.isna(value):
        return ""

    normalized = unicodedata.normalize("NFC", str(value)).translate(
        _PUNCTUATION_MAP
    )
    normalized = re.sub(r"\s+", " ", normalized).strip()
    normalized = "".join(
        character
        for character in unicodedata.normalize("NFKD", normalized)
        if not unicodedata.combining(character)
    ).casefold()

    if kind == "track":
        normalized = _FEATURED_ARTIST.sub("", normalized)
        normalized = _TRACK_SUFFIX.sub("", normalized)
    else:
        normalized = re.sub(r"^the\s+", "", normalized)

    normalized = normalized.replace("&", " and ")
    normalized = re.sub(r"[^\w\s]", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def match_lastfm_tracks(
    interactions: pd.DataFrame,
    spotify_tracks: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int | float]]:
    missing_interaction_columns = sorted(
        _REQUIRED_INTERACTION_COLUMNS - set(interactions.columns)
    )
    if missing_interaction_columns:
        raise ValueError(
            "Missing Last.fm interaction columns: "
            f"{missing_interaction_columns}"
        )
    missing_spotify_columns = sorted(
        _REQUIRED_SPOTIFY_COLUMNS - set(spotify_tracks.columns)
    )
    if missing_spotify_columns:
        raise ValueError(
            f"Missing clustered Spotify columns: {missing_spotify_columns}"
        )
    if interactions.empty:
        raise ValueError("The Last.fm interaction data is empty.")

    source = interactions.copy()
    source["artist_key"] = (
        source["artist_key"].astype("string").str.strip().str.casefold()
    )
    source["track_key"] = (
        source["track_key"].astype("string").str.strip().str.casefold()
    )
    normalized_artist = source["artist_name"].map(
        lambda value: normalize_match_key(value, "artist")
    )
    normalized_track = source["track_name"].map(
        lambda value: normalize_match_key(value, "track")
    )
    stale_keys = source["artist_key"].ne(normalized_artist) | source[
        "track_key"
    ].ne(normalized_track)
    if stale_keys.any():
        raise ValueError(
            "Last.fm name keys do not match the normalized artist and track names. "
            "Regenerate the interaction data from the current cleaned source."
        )

    invalid_identity = source[["artist_key", "track_key"]].isna().any(axis=1)
    invalid_identity |= source["artist_key"].eq("").fillna(False)
    invalid_identity |= source["track_key"].eq("").fillna(False)
    if invalid_identity.any():
        raise ValueError(
            f"Found {int(invalid_identity.sum())} interactions without track identity."
        )

    catalog = spotify_tracks.loc[:, ["track_id", "track_name", "artists"]].copy()
    catalog = catalog.dropna(subset=["track_id", "track_name", "artists"])
    catalog["track_id"] = catalog["track_id"].astype(str).str.strip()
    catalog["track_key"] = catalog["track_name"].map(
        lambda value: normalize_match_key(value, "track")
    )
    catalog["artist_name"] = catalog["artists"].astype(str).str.split(";")
    catalog = catalog.explode("artist_name")
    catalog["artist_key"] = catalog["artist_name"].map(
        lambda value: normalize_match_key(value, "artist")
    )
    catalog = catalog.loc[
        catalog["track_id"].ne("")
        & catalog["track_key"].ne("")
        & catalog["artist_key"].ne("")
    ].drop_duplicates(["artist_key", "track_key", "track_id"])

    candidate_lookup = (
        catalog.groupby(["artist_key", "track_key"], sort=True)["track_id"]
        .agg(lambda values: sorted(set(values)))
        .to_dict()
    )
    identities = (
        source.groupby(["artist_key", "track_key"], sort=True, as_index=False)
        .agg(
            artist_name=("artist_name", "first"),
            track_name=("track_name", "first"),
        )
    )
    identities["candidate_spotify_track_ids"] = [
        json.dumps(
            candidate_lookup.get((artist_key, track_key), []),
            ensure_ascii=False,
        )
        for artist_key, track_key in zip(
            identities["artist_key"],
            identities["track_key"],
            strict=True,
        )
    ]
    candidate_lists = identities["candidate_spotify_track_ids"].map(json.loads)
    identities["match_status"] = candidate_lists.map(
        lambda candidates: (
            "unique" if len(candidates) == 1 else "ambiguous" if candidates else "unmatched"
        )
    )
    identities["spotify_track_id"] = candidate_lists.map(
        lambda candidates: candidates[0] if len(candidates) == 1 else pd.NA
    )
    mapping = identities.loc[
        :,
        [
            "artist_key",
            "track_key",
            "artist_name",
            "track_name",
            "spotify_track_id",
            "candidate_spotify_track_ids",
            "match_status",
        ],
    ]

    unique_mapping = mapping.loc[
        mapping["match_status"].eq("unique"),
        ["artist_key", "track_key", "spotify_track_id"],
    ]
    matched_interactions = source.merge(
        unique_mapping,
        on=["artist_key", "track_key"],
        how="inner",
        validate="many_to_one",
    ).rename(columns={"spotify_track_id": "track_id"})

    status_counts = mapping["match_status"].value_counts()
    total_interactions = len(source)
    total_plays = float(pd.to_numeric(source["play_count"], errors="raise").sum())
    matched_interactions_count = len(matched_interactions)
    matched_plays = float(
        pd.to_numeric(matched_interactions["play_count"], errors="raise").sum()
    )
    candidate_matched = int(mapping["match_status"].ne("unmatched").sum())
    unique_matched = int(status_counts.get("unique", 0))
    summary: dict[str, int | float] = {
        "lastfm_track_identities": len(mapping),
        "unique_matches": unique_matched,
        "ambiguous_matches": int(status_counts.get("ambiguous", 0)),
        "unmatched_tracks": int(status_counts.get("unmatched", 0)),
        "candidate_track_coverage": (
            candidate_matched / len(mapping) if len(mapping) else 0.0
        ),
        "unique_track_coverage": (
            unique_matched / len(mapping) if len(mapping) else 0.0
        ),
        "lastfm_interaction_pairs": total_interactions,
        "uniquely_mapped_interaction_pairs": matched_interactions_count,
        "interaction_pair_coverage": (
            matched_interactions_count / total_interactions
            if total_interactions
            else 0.0
        ),
        "total_plays": total_plays,
        "uniquely_mapped_plays": matched_plays,
        "play_count_coverage": matched_plays / total_plays if total_plays else 0.0,
    }
    return mapping, matched_interactions, summary


def run(
    interactions_path: Path = DEFAULT_INTERACTIONS_PATH,
    spotify_path: Path = DEFAULT_SPOTIFY_PATH,
    mapping_path: Path = DEFAULT_MAPPING_PATH,
    matched_interactions_path: Path = DEFAULT_MATCHED_INTERACTIONS_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, object]:
    for path in (interactions_path, spotify_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required input file not found: {path}")

    interactions = pd.read_csv(interactions_path, low_memory=False)
    spotify_tracks = pd.read_csv(spotify_path, low_memory=False)
    mapping, matched_interactions, summary = match_lastfm_tracks(
        interactions,
        spotify_tracks,
    )
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    matched_interactions_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(mapping_path, index=False)
    matched_interactions.to_csv(matched_interactions_path, index=False)

    report: dict[str, object] = {
        "lastfm_interactions_file": str(interactions_path),
        "spotify_catalog_file": str(spotify_path),
        "matching_method": "exact_normalized_artist_and_track_name",
        "ambiguous_match_policy": "record_candidates_but_exclude_from_model_data",
        **summary,
        "outputs": {
            "mapping": str(mapping_path),
            "matched_interactions": str(matched_interactions_path),
        },
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_file"] = str(report_path)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Match Last.fm tracks to unique Spotify catalog tracks."
    )
    parser.add_argument("--interactions", type=Path, default=DEFAULT_INTERACTIONS_PATH)
    parser.add_argument("--spotify", type=Path, default=DEFAULT_SPOTIFY_PATH)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING_PATH)
    parser.add_argument(
        "--matched-interactions",
        type=Path,
        default=DEFAULT_MATCHED_INTERACTIONS_PATH,
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    print(
        json.dumps(
            run(
                interactions_path=arguments.interactions,
                spotify_path=arguments.spotify,
                mapping_path=arguments.mapping,
                matched_interactions_path=arguments.matched_interactions,
                report_path=arguments.report,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )
