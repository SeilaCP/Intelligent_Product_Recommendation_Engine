from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

from src.config import PROJECT_ROOT


TRACK_ID_COLUMN = "track_id"
TRACK_NAME_COLUMN = "track_name"
ARTIST_COLUMN = "artists"
GENRE_COLUMN = "track_genre"
NUMERICAL_FEATURES = (
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "tempo",
    "loudness",
    "duration_ms",
)
UNIT_INTERVAL_FEATURES = (
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
)
REQUIRED_COLUMNS = {
    TRACK_ID_COLUMN,
    TRACK_NAME_COLUMN,
    ARTIST_COLUMN,
    GENRE_COLUMN,
    *NUMERICAL_FEATURES,
}
GENRE_DELIMITER = "|"


@dataclass(frozen=True)
class FeatureConfig:
    track_id_column: str
    track_name_column: str
    artist_column: str
    genre_column: str
    numerical_features: tuple[str, ...]
    genre_feature_columns: tuple[str, ...]
    feature_columns: tuple[str, ...]
    genre_delimiter: str
    genre_aggregation: str
    duration_unit: str
    imputation_strategy: str
    invalid_tempo_policy: str
    outlier_detection: str


@dataclass
class PreprocessingArtifacts:
    genre_encoder: MultiLabelBinarizer
    numeric_imputer: SimpleImputer
    scaler: StandardScaler
    config: FeatureConfig


@dataclass
class FeatureEngineeringResult:
    tracks: pd.DataFrame
    feature_matrix: np.ndarray
    preprocessors: PreprocessingArtifacts
    report: dict[str, object]


def _parse_genres(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return sorted(
        {
            genre.strip()
            for genre in str(value).split(GENRE_DELIMITER)
            if genre.strip()
        }
    )


def _aggregate_track_rows(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    missing_columns = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing required feature columns: {missing_columns}")

    input_rows = len(frame)
    tracks = frame.drop_duplicates().copy()
    exact_duplicate_rows = input_rows - len(tracks)

    invalid_identity = tracks[
        [TRACK_ID_COLUMN, TRACK_NAME_COLUMN, ARTIST_COLUMN]
    ].isna().any(axis=1)
    for column in (TRACK_ID_COLUMN, TRACK_NAME_COLUMN, ARTIST_COLUMN):
        invalid_identity |= tracks[column].astype("string").str.strip().eq("").fillna(False)
    invalid_identity_rows = int(invalid_identity.sum())
    tracks = tracks.loc[~invalid_identity].copy()
    if tracks.empty:
        raise ValueError("No tracks with valid track ID, track name, and artist remain.")

    for column in (TRACK_ID_COLUMN, TRACK_NAME_COLUMN, ARTIST_COLUMN):
        tracks[column] = tracks[column].astype(str).str.strip()

    numeric_for_check = tracks.loc[:, NUMERICAL_FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )
    grouped_numeric = numeric_for_check.groupby(tracks[TRACK_ID_COLUMN], sort=False)
    inconsistent_features = [
        column
        for column in NUMERICAL_FEATURES
        if (grouped_numeric[column].nunique(dropna=True) > 1).any()
    ]
    grouped_identity = tracks.groupby(TRACK_ID_COLUMN, sort=False)
    inconsistent_identity = [
        column
        for column in (TRACK_NAME_COLUMN, ARTIST_COLUMN)
        if (grouped_identity[column].nunique(dropna=True) > 1).any()
    ]
    if inconsistent_identity or inconsistent_features:
        inconsistent = inconsistent_identity + inconsistent_features
        raise ValueError(
            "Repeated track IDs have conflicting values in: "
            f"{sorted(inconsistent)}. Resolve these records before feature engineering."
        )

    tracks[GENRE_COLUMN] = tracks[GENRE_COLUMN].map(
        lambda value: GENRE_DELIMITER.join(_parse_genres(value))
    )
    aggregation = {
        column: "first"
        for column in tracks.columns
        if column not in (TRACK_ID_COLUMN, GENRE_COLUMN)
    }
    aggregation[GENRE_COLUMN] = lambda values: GENRE_DELIMITER.join(
        sorted({genre for value in values for genre in _parse_genres(value)})
    )
    aggregated = (
        tracks.groupby(TRACK_ID_COLUMN, sort=False, as_index=False)
        .agg(aggregation)
        .loc[:, tracks.columns]
    )
    genre_sets = aggregated[GENRE_COLUMN].map(_parse_genres)
    report = {
        "input_rows": input_rows,
        "exact_duplicate_rows_removed": exact_duplicate_rows,
        "rows_without_valid_identity_removed": invalid_identity_rows,
        "unique_tracks": len(aggregated),
        "tracks_with_multiple_genres": int(genre_sets.map(len).gt(1).sum()),
    }
    return aggregated, report


def _numeric_features(
    tracks: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int], dict[str, int]]:
    raw_numeric = tracks.loc[:, NUMERICAL_FEATURES]
    numeric = raw_numeric.apply(pd.to_numeric, errors="coerce")
    invalid_conversions = {
        column: int((raw_numeric[column].notna() & numeric[column].isna()).sum())
        for column in NUMERICAL_FEATURES
    }
    invalid_values: dict[str, int] = {}
    for column in UNIT_INTERVAL_FEATURES:
        invalid = numeric[column].notna() & ~numeric[column].between(0, 1)
        invalid_values[column] = int(invalid.sum())
        numeric.loc[invalid, column] = np.nan
    for column in ("tempo", "duration_ms"):
        invalid = numeric[column].notna() & numeric[column].le(0)
        invalid_values[column] = int(invalid.sum())
        numeric.loc[invalid, column] = np.nan

    all_missing = [column for column in NUMERICAL_FEATURES if numeric[column].notna().sum() == 0]
    if all_missing:
        raise ValueError(
            f"Cannot impute numerical features with no valid values: {all_missing}"
        )
    return numeric, invalid_conversions, invalid_values


def _numeric_feature_summary(numeric: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    summary: dict[str, dict[str, float | int]] = {}
    for column in NUMERICAL_FEATURES:
        values = numeric[column].dropna()
        lower_quartile = float(values.quantile(0.25))
        upper_quartile = float(values.quantile(0.75))
        interquartile_range = upper_quartile - lower_quartile
        lower_bound = lower_quartile - 1.5 * interquartile_range
        upper_bound = upper_quartile + 1.5 * interquartile_range
        summary[column] = {
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "iqr_outlier_count": int(
                ((values < lower_bound) | (values > upper_bound)).sum()
            ),
        }
    return summary


def _transform_prepared_tracks(
    tracks: pd.DataFrame,
    preprocessors: PreprocessingArtifacts,
) -> np.ndarray:
    genre_sets = tracks[preprocessors.config.genre_column].map(_parse_genres).tolist()
    known_genres = set(preprocessors.genre_encoder.classes_.tolist())
    unknown_genres = sorted(
        {genre for genres in genre_sets for genre in genres} - known_genres
    )
    if unknown_genres:
        raise ValueError(
            "Encountered genre labels not present when the encoder was fitted: "
            f"{unknown_genres}"
        )

    genre_matrix = preprocessors.genre_encoder.transform(genre_sets).astype(np.float64)
    numeric, _, _ = _numeric_features(tracks)
    imputed_numeric = preprocessors.numeric_imputer.transform(numeric)
    scaled_numeric = preprocessors.scaler.transform(imputed_numeric)
    return np.hstack((genre_matrix, scaled_numeric))


def fit_feature_engineering(frame: pd.DataFrame) -> FeatureEngineeringResult:
    tracks, report = _aggregate_track_rows(frame)
    genre_sets = tracks[GENRE_COLUMN].map(_parse_genres).tolist()
    if not any(genre_sets):
        raise ValueError("The dataset contains no usable genre labels.")

    genre_encoder = MultiLabelBinarizer()
    genre_encoder.fit(genre_sets)
    numeric, invalid_conversions, invalid_values = _numeric_features(tracks)
    numeric_summary = _numeric_feature_summary(numeric)
    numeric_imputer = SimpleImputer(strategy="median")
    imputed_numeric = numeric_imputer.fit_transform(numeric)
    scaler = StandardScaler()
    scaler.fit(imputed_numeric)

    genre_feature_columns = tuple(
        f"genre__{genre}" for genre in genre_encoder.classes_.tolist()
    )
    config = FeatureConfig(
        track_id_column=TRACK_ID_COLUMN,
        track_name_column=TRACK_NAME_COLUMN,
        artist_column=ARTIST_COLUMN,
        genre_column=GENRE_COLUMN,
        numerical_features=NUMERICAL_FEATURES,
        genre_feature_columns=genre_feature_columns,
        feature_columns=genre_feature_columns + NUMERICAL_FEATURES,
        genre_delimiter=GENRE_DELIMITER,
        genre_aggregation="multi_hot_by_track_id",
        duration_unit="milliseconds",
        imputation_strategy="median",
        invalid_tempo_policy="values less than or equal to zero are treated as missing",
        outlier_detection="1.5*IQR diagnostic only; outliers are not removed",
    )
    preprocessors = PreprocessingArtifacts(
        genre_encoder=genre_encoder,
        numeric_imputer=numeric_imputer,
        scaler=scaler,
        config=config,
    )
    feature_matrix = _transform_prepared_tracks(tracks, preprocessors)
    report.update(
        {
            "genre_count": len(genre_feature_columns),
            "feature_count": feature_matrix.shape[1],
            "feature_matrix_shape": list(feature_matrix.shape),
            "invalid_values_treated_as_missing": invalid_values,
            "invalid_tempo_values_treated_as_missing": invalid_values["tempo"],
            "numeric_conversion_failures": invalid_conversions,
            "numeric_feature_summary": numeric_summary,
            "numeric_values_imputed": {
                column: int(numeric[column].isna().sum())
                for column in NUMERICAL_FEATURES
            },
        }
    )
    return FeatureEngineeringResult(
        tracks=tracks,
        feature_matrix=feature_matrix,
        preprocessors=preprocessors,
        report=report,
    )


def transform_track_features(
    frame: pd.DataFrame,
    preprocessors: PreprocessingArtifacts,
) -> tuple[pd.DataFrame, np.ndarray]:
    tracks, _ = _aggregate_track_rows(frame)
    feature_matrix = _transform_prepared_tracks(tracks, preprocessors)
    return tracks, feature_matrix


def save_preprocessors(
    preprocessors: PreprocessingArtifacts,
    artifacts_dir: Path,
) -> dict[str, Path]:
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "genre_encoder": artifacts_dir / "genre_encoder.joblib",
        "numeric_imputer": artifacts_dir / "numeric_imputer.joblib",
        "scaler": artifacts_dir / "scaler.joblib",
        "feature_config": artifacts_dir / "feature_config.joblib",
    }
    joblib.dump(preprocessors.genre_encoder, paths["genre_encoder"])
    joblib.dump(preprocessors.numeric_imputer, paths["numeric_imputer"])
    joblib.dump(preprocessors.scaler, paths["scaler"])
    joblib.dump(asdict(preprocessors.config), paths["feature_config"])
    return paths


def load_preprocessors(artifacts_dir: Path) -> PreprocessingArtifacts:
    config_values = joblib.load(artifacts_dir / "feature_config.joblib")
    return PreprocessingArtifacts(
        genre_encoder=joblib.load(artifacts_dir / "genre_encoder.joblib"),
        numeric_imputer=joblib.load(artifacts_dir / "numeric_imputer.joblib"),
        scaler=joblib.load(artifacts_dir / "scaler.joblib"),
        config=FeatureConfig(**config_values),
    )


def run(
    input_path: Path | None = None,
    artifacts_dir: Path | None = None,
) -> dict[str, object]:
    input_path = input_path or PROJECT_ROOT / "data" / "raw" / "spotify" / "clean_track.csv"
    artifacts_dir = artifacts_dir or PROJECT_ROOT / "models" / "artifacts"
    frame = pd.read_csv(input_path, low_memory=False)
    result = fit_feature_engineering(frame)
    artifact_paths = save_preprocessors(result.preprocessors, artifacts_dir)
    return {
        **result.report,
        "artifact_paths": {name: str(path) for name, path in artifact_paths.items()},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Engineer and save Spotify track preprocessing artifacts."
    )
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--artifacts", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    print(
        json.dumps(
            run(input_path=arguments.input, artifacts_dir=arguments.artifacts),
            indent=2,
            ensure_ascii=False,
        )
    )
