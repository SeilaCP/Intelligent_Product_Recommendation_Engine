from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.spotify_feature_engineering import (
    fit_feature_engineering,
    load_preprocessors,
    save_preprocessors,
    transform_track_features,
)


def _tracks() -> pd.DataFrame:
    rows = [
        {
            "track_id": "track-1",
            "track_name": "First Song",
            "artists": "Artist A",
            "album_name": "Album A",
            "track_genre": "rock",
            "danceability": 0.4,
            "energy": 0.5,
            "valence": 0.3,
            "acousticness": 0.2,
            "instrumentalness": 0.0,
            "speechiness": 0.05,
            "tempo": 0.0,
            "loudness": -8.0,
            "duration_ms": 180000,
        },
        {
            "track_id": "track-1",
            "track_name": "First Song",
            "artists": "Artist A",
            "album_name": "Album A",
            "track_genre": "pop",
            "danceability": 0.4,
            "energy": 0.5,
            "valence": 0.3,
            "acousticness": 0.2,
            "instrumentalness": 0.0,
            "speechiness": 0.05,
            "tempo": 0.0,
            "loudness": -8.0,
            "duration_ms": 180000,
        },
        {
            "track_id": "track-2",
            "track_name": "Second Song",
            "artists": "Artist B",
            "album_name": "Album B",
            "track_genre": "pop",
            "danceability": 0.6,
            "energy": 0.7,
            "valence": 0.8,
            "acousticness": 0.1,
            "instrumentalness": 0.0,
            "speechiness": 0.04,
            "tempo": 120.0,
            "loudness": -5.0,
            "duration_ms": 210000,
        },
        {
            "track_id": "track-3",
            "track_name": "Third Song",
            "artists": "Artist C",
            "album_name": "Album C",
            "track_genre": "jazz",
            "danceability": 0.5,
            "energy": 0.6,
            "valence": 0.4,
            "acousticness": 0.3,
            "instrumentalness": 0.1,
            "speechiness": 0.06,
            "tempo": 90.0,
            "loudness": -6.0,
            "duration_ms": 195000,
        },
    ]
    return pd.DataFrame(rows)


def test_fit_aggregates_track_genres_and_imputes_invalid_tempo() -> None:
    frame = _tracks()
    frame.loc[2, "energy"] = np.nan
    frame.loc[2, "danceability"] = 1.2
    result = fit_feature_engineering(frame)

    assert len(result.tracks) == 3
    assert result.tracks.loc[0, "track_genre"] == "pop|rock"
    assert result.report["tracks_with_multiple_genres"] == 1
    assert result.report["invalid_tempo_values_treated_as_missing"] == 1
    assert result.report["invalid_values_treated_as_missing"]["danceability"] == 1
    assert result.report["numeric_values_imputed"]["energy"] == 1
    assert result.report["numeric_values_imputed"]["danceability"] == 1
    assert result.preprocessors.numeric_imputer.statistics_[6] == 105.0
    assert result.preprocessors.numeric_imputer.statistics_[1] == 0.55
    assert result.feature_matrix.shape == (3, 3 + 9)
    assert np.isfinite(result.feature_matrix).all()

    first_track = result.feature_matrix[0]
    genre_columns = result.preprocessors.config.genre_feature_columns
    assert first_track[genre_columns.index("genre__pop")] == 1
    assert first_track[genre_columns.index("genre__rock")] == 1


def test_saved_preprocessors_transform_with_the_fitted_feature_order(
    tmp_path,
) -> None:
    result = fit_feature_engineering(_tracks())
    save_preprocessors(result.preprocessors, tmp_path)
    loaded = load_preprocessors(tmp_path)

    tracks, transformed = transform_track_features(_tracks(), loaded)

    assert tracks["track_id"].is_unique
    np.testing.assert_allclose(transformed, result.feature_matrix)
    assert loaded.config.feature_columns == result.preprocessors.config.feature_columns


def test_conflicting_audio_values_for_same_track_id_are_rejected() -> None:
    frame = _tracks()
    frame.loc[1, "energy"] = 0.9

    with pytest.raises(ValueError, match="conflicting values"):
        fit_feature_engineering(frame)
