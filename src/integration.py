from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

from src.data_loader import resolve_project_root


def normalize_match_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(character for character in text if not unicodedata.combining(character))
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.strip().split())


def build_unique_lastfm_pairs(lastfm: pd.DataFrame) -> pd.DataFrame:
    pairs = (
        lastfm[["artist_name", "track_name", "musicbrainz_track_id"]]
        .drop_duplicates()
        .copy()
    )
    pairs["artist_key"] = pairs["artist_name"].map(normalize_match_text)
    pairs["track_key"] = pairs["track_name"].map(normalize_match_text)
    return pairs[(pairs["artist_key"] != "") & (pairs["track_key"] != "")].copy()


def build_spotify_lookup(spotify: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    spotify = spotify.copy()
    spotify["artist_key"] = spotify["artists"].map(normalize_match_text)
    spotify["track_key"] = spotify["track_name_clean"].fillna(spotify["track_name"]).map(
        normalize_match_text
    )
    return spotify, spotify.groupby(["artist_key", "track_key"], sort=False)


def integrate_tracks(
    lastfm: pd.DataFrame,
    spotify: pd.DataFrame,
    fuzzy_threshold: int = 90,
) -> tuple[pd.DataFrame, dict]:
    lastfm_pairs = build_unique_lastfm_pairs(lastfm)
    spotify_lookup, grouped = build_spotify_lookup(spotify)

    spotify_candidates = (
        spotify_lookup[["track_id", "artists", "track_name", "artist_key", "track_key"]]
        .drop_duplicates()
        .copy()
    )
    candidate_by_pair = spotify_candidates.groupby(["artist_key", "track_key"], sort=False)
    exact_candidates = {
        (artist_key, track_key): candidates
        for (artist_key, track_key), candidates in candidate_by_pair
    }

    artists_by_key: dict[str, list[str]] = {}
    for artist_key in spotify_candidates["artist_key"].dropna().unique():
        if artist_key:
            artists_by_key.setdefault(artist_key, []).append(artist_key)

    artist_track_candidates: dict[str, pd.DataFrame] = {
        artist_key: candidates
        for artist_key, candidates in spotify_candidates.groupby("artist_key", sort=False)
    }
    artist_keys = list(artist_track_candidates)

    mappings: list[dict] = []
    exact_count = 0
    fuzzy_count = 0
    ambiguous_count = 0

    for pair in lastfm_pairs.itertuples(index=False):
        pair_artist = normalize_match_text(pair.artist_name)
        pair_track = normalize_match_text(pair.track_name)
        exact = exact_candidates.get((pair_artist, pair_track))

        if exact is not None and not exact.empty:
            match_type = "exact"
            selected = exact
            confidence = 100.0
            exact_count += 1
        else:
            selected = pd.DataFrame()
            confidence = 0.0
            match_type = "unmatched"

            artist_match = process.extractOne(
                pair_artist,
                artist_keys,
                scorer=fuzz.ratio,
                score_cutoff=fuzzy_threshold,
            )
            if artist_match:
                matched_artist_key, artist_score, _ = artist_match
                artist_tracks = artist_track_candidates[matched_artist_key]
                track_match = process.extractOne(
                    pair_track,
                    artist_tracks["track_key"].unique().tolist(),
                    scorer=fuzz.ratio,
                    score_cutoff=fuzzy_threshold,
                )
                if track_match:
                    matched_track_key, track_score, _ = track_match
                    selected = artist_tracks[
                        artist_tracks["track_key"] == matched_track_key
                    ].drop_duplicates()
                    confidence = round((artist_score + track_score) / 2, 2)
                    match_type = "fuzzy"
                    fuzzy_count += 1

        if not selected.empty:
            selected = selected.drop_duplicates(subset=["track_id"])
            for candidate in selected.itertuples(index=False):
                mappings.append(
                    {
                        "musicbrainz_track_id": pair.musicbrainz_track_id,
                        "lastfm_artist_name": pair.artist_name,
                        "lastfm_track_name": pair.track_name,
                        "lastfm_artist_key": pair_artist,
                        "lastfm_track_key": pair_track,
                        "spotify_track_id": candidate.track_id,
                        "spotify_artist_name": candidate.artists,
                        "spotify_track_name": candidate.track_name,
                        "match_type": match_type,
                        "match_confidence": confidence,
                        "ambiguous": bool(len(selected) > 1),
                    }
                )
            if len(selected) > 1:
                ambiguous_count += 1

    mapping = pd.DataFrame(mappings)
    if mapping.empty:
        mapping = pd.DataFrame(
            columns=[
                "musicbrainz_track_id",
                "lastfm_artist_name",
                "lastfm_track_name",
                "lastfm_artist_key",
                "lastfm_track_key",
                "spotify_track_id",
                "spotify_artist_name",
                "spotify_track_name",
                "match_type",
                "match_confidence",
                "ambiguous",
            ]
        )

    event_match_count = 0
    if not mapping.empty:
        matched_pairs = mapping[
            ["lastfm_artist_name", "lastfm_track_name"]
        ].drop_duplicates()
        matched_events = lastfm.merge(
            matched_pairs,
            left_on=["artist_name", "track_name"],
            right_on=["lastfm_artist_name", "lastfm_track_name"],
            how="inner",
        )
        event_match_count = len(matched_events)

    report = {
        "lastfm_unique_pairs": len(lastfm_pairs),
        "spotify_unique_tracks": int(spotify["track_id"].nunique()),
        "exact_match_pairs": exact_count,
        "fuzzy_match_pairs": fuzzy_count,
        "unmatched_pairs": len(lastfm_pairs) - exact_count - fuzzy_count,
        "ambiguous_pair_count": ambiguous_count,
        "mapping_rows": len(mapping),
        "matched_lastfm_events": event_match_count,
        "lastfm_event_coverage_percent": round(
            event_match_count / len(lastfm) * 100, 4
        ) if len(lastfm) else 0.0,
        "unique_pair_coverage_percent": round(
            (exact_count + fuzzy_count) / len(lastfm_pairs) * 100, 4
        ) if len(lastfm_pairs) else 0.0,
    }
    return mapping, report


def run(
    lastfm_path: Path | None = None,
    spotify_path: Path | None = None,
) -> dict:
    project_root = resolve_project_root()
    interim_dir = project_root / "data" / "interim"
    lastfm_path = lastfm_path or interim_dir / "clean_lastfm.csv"
    spotify_path = spotify_path or interim_dir / "clean_track.csv"
    processed_dir = project_root / "data" / "processed"

    lastfm = pd.read_csv(lastfm_path)
    spotify = pd.read_csv(spotify_path)
    mapping, report = integrate_tracks(lastfm, spotify)

    mapping.to_csv(interim_dir / "track_mapping.csv", index=False)
    with (interim_dir / "phase4_integration_report.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 4 track integration")
    parser.add_argument("--lastfm", type=Path, default=None)
    parser.add_argument("--spotify", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    print(json.dumps(run(arguments.lastfm, arguments.spotify), indent=2, ensure_ascii=False))
