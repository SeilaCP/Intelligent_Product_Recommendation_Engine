from __future__ import annotations

import pandas as pd

from src.lastfm_matching import match_lastfm_tracks, normalize_match_key


def test_normalizes_accents_features_and_remaster_suffixes() -> None:
    assert normalize_match_key("Beyoncé", "artist") == "beyonce"
    assert (
        normalize_match_key("Café (feat. Guest) - Remastered 2018", "track")
        == "cafe"
    )
    assert normalize_match_key("The Beatles", "artist") == "beatles"


def test_only_unique_spotify_matches_enter_mapped_interactions() -> None:
    interactions = pd.DataFrame(
        [
            {
                "user_id": "listener-a",
                "artist_name": "The Cafe Band",
                "track_name": "Café",
                "artist_key": "cafe band",
                "track_key": "cafe",
                "play_count": 3,
                "user_suspicious": False,
            },
            {
                "user_id": "listener-b",
                "artist_name": "The Cafe Band",
                "track_name": "Café",
                "artist_key": "cafe band",
                "track_key": "cafe",
                "play_count": 2,
                "user_suspicious": False,
            },
            {
                "user_id": "listener-a",
                "artist_name": "Test Band",
                "track_name": "Shared Song",
                "artist_key": "test band",
                "track_key": "shared song",
                "play_count": 1,
                "user_suspicious": False,
            },
            {
                "user_id": "listener-a",
                "artist_name": "Missing Artist",
                "track_name": "Unknown",
                "artist_key": "missing artist",
                "track_key": "unknown",
                "play_count": 1,
                "user_suspicious": False,
            },
        ]
    )
    spotify_tracks = pd.DataFrame(
        [
            {
                "track_id": "cafe-track",
                "track_name": "Cafe - Remastered 2018",
                "artists": "Cafe Band",
            },
            {
                "track_id": "shared-a",
                "track_name": "Shared Song",
                "artists": "Test Band",
            },
            {
                "track_id": "shared-b",
                "track_name": "Shared Song",
                "artists": "Test Band",
            },
        ]
    )

    mapping, mapped_interactions, report = match_lastfm_tracks(
        interactions,
        spotify_tracks,
    )

    cafe = mapping.loc[mapping["track_key"].eq("cafe")].iloc[0]
    shared = mapping.loc[mapping["track_key"].eq("shared song")].iloc[0]
    unknown = mapping.loc[mapping["track_key"].eq("unknown")].iloc[0]
    assert cafe["match_status"] == "unique"
    assert cafe["spotify_track_id"] == "cafe-track"
    assert shared["match_status"] == "ambiguous"
    assert pd.isna(shared["spotify_track_id"])
    assert unknown["match_status"] == "unmatched"
    assert mapped_interactions["track_id"].tolist() == [
        "cafe-track",
        "cafe-track",
    ]
    assert report["unique_matches"] == 1
    assert report["ambiguous_matches"] == 1
    assert report["unmatched_tracks"] == 1
    assert report["uniquely_mapped_interaction_pairs"] == 2
