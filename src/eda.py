from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_loader import (
    build_data_dictionary,
    load_lastfm,
    load_spotify,
    resolve_project_root,
)


def top_counts(frame: pd.DataFrame, column: str, limit: int = 20) -> pd.DataFrame:
    return (
        frame[column]
        .value_counts()
        .head(limit)
        .rename_axis(column)
        .reset_index(name="count")
    )


def run(lastfm_path: Path | None = None, spotify_path: Path | None = None) -> dict:
    project_root = resolve_project_root()
    processed_dir = project_root / "data" / "processed"
    plots_dir = project_root / "reports" / "figures"
    plots_dir.mkdir(parents=True, exist_ok=True)

    lastfm = load_lastfm(lastfm_path)
    spotify = load_spotify(spotify_path)

    lastfm["timestamp"] = pd.to_datetime(lastfm["timestamp"], errors="coerce")
    lastfm["signup_date"] = pd.to_datetime(lastfm["signup_date"], errors="coerce")

    data_dictionary = pd.concat(
        [
            build_data_dictionary(lastfm, "lastfm"),
            build_data_dictionary(spotify, "spotify"),
        ],
        ignore_index=True,
    )
    data_dictionary.to_csv(processed_dir / "data_dictionary.csv", index=False)

    listening_per_user = lastfm.groupby("user_id").size()
    listening_per_track = lastfm.groupby(["track_name", "artist_name"]).size()
    listening_per_artist = lastfm.groupby("artist_name").size()
    track_counts = listening_per_track.sort_values(ascending=False)
    artist_counts = listening_per_artist.sort_values(ascending=False)

    numeric_features = [
        "popularity",
        "duration_ms",
        "danceability",
        "energy",
        "loudness",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
        "tempo",
    ]

    summary = {
        "lastfm": {
            "shape": list(lastfm.shape),
            "unique_users": int(lastfm["user_id"].nunique()),
            "unique_artists": int(lastfm["artist_name"].nunique()),
            "unique_tracks": int(lastfm["track_name"].nunique()),
            "unique_track_ids": int(lastfm["musicbrainz_track_id"].nunique()),
            "duplicate_events": int(lastfm.duplicated().sum()),
            "missing_values": lastfm.isna().sum().astype(int).to_dict(),
            "timestamp_min": str(lastfm["timestamp"].min()),
            "timestamp_max": str(lastfm["timestamp"].max()),
            "invalid_timestamp_count": int(lastfm["timestamp"].isna().sum()),
            "events_per_user": {
                "mean": round(float(listening_per_user.mean()), 2),
                "median": round(float(listening_per_user.median()), 2),
                "min": int(listening_per_user.min()),
                "max": int(listening_per_user.max()),
            },
            "top_artists": artist_counts.head(10).rename("count").reset_index().to_dict("records"),
            "top_tracks": track_counts.head(10).rename("count").reset_index().to_dict("records"),
        },
        "spotify": {
            "shape": list(spotify.shape),
            "unique_track_ids": int(spotify["track_id"].nunique()),
            "duplicate_track_id_rows": int(spotify.duplicated(subset=["track_id"]).sum()),
            "unique_genres": int(spotify["track_genre"].nunique()),
            "missing_values": spotify.isna().sum().astype(int).to_dict(),
            "genre_counts": spotify["track_genre"].value_counts().head(20).to_dict(),
            "numeric_summary": {
                column: {
                    "min": round(float(spotify[column].min()), 4),
                    "median": round(float(spotify[column].median()), 4),
                    "mean": round(float(spotify[column].mean()), 4),
                    "max": round(float(spotify[column].max()), 4),
                }
                for column in numeric_features
            },
        },
    }

    with (processed_dir / "phase1_phase2_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    top_artist_frame = artist_counts.head(15).rename("count").reset_index()
    top_track_frame = top_counts(lastfm, "track_name", 15)
    genre_counts = spotify["track_genre"].value_counts().head(20)

    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=top_artist_frame, x="count", y="artist_name", ax=ax)
    ax.set_title("Top 15 Last.fm Artists")
    ax.set_xlabel("Listening Events")
    ax.set_ylabel("Artist")
    fig.tight_layout()
    fig.savefig(plots_dir / "lastfm_top_artists.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=top_track_frame, x="count", y="track_name", ax=ax)
    ax.set_title("Top 15 Last.fm Tracks")
    ax.set_xlabel("Listening Events")
    ax.set_ylabel("Track")
    fig.tight_layout()
    fig.savefig(plots_dir / "lastfm_top_tracks.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    listening_per_user.plot.hist(bins=40, ax=ax)
    ax.set_title("Last.fm Listening Events per User")
    ax.set_xlabel("Listening Events")
    ax.set_ylabel("Number of Users")
    fig.tight_layout()
    fig.savefig(plots_dir / "lastfm_events_per_user.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(track_counts, bins=50, ax=ax)
    ax.set_xscale("log")
    ax.set_title("Last.fm Track Long-Tail Distribution")
    ax.set_xlabel("Listening Events per Track (log scale)")
    ax.set_ylabel("Number of Tracks")
    fig.tight_layout()
    fig.savefig(plots_dir / "lastfm_track_long_tail.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 7))
    genre_counts.sort_values().plot.barh(ax=ax)
    ax.set_title("Top 20 Spotify Genres")
    ax.set_xlabel("Number of Tracks")
    ax.set_ylabel("Genre")
    fig.tight_layout()
    fig.savefig(plots_dir / "spotify_top_genres.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(3, 4, figsize=(16, 10), squeeze=False)
    for axis, column in zip(axes.ravel(), numeric_features):
        sns.histplot(spotify[column].dropna(), bins=40, ax=axis)
        axis.set_title(column)
        axis.set_xlabel(column)
    for axis in axes.ravel()[len(numeric_features):]:
        axis.axis("off")
    fig.suptitle("Spotify Audio Feature Distributions", y=1.02)
    fig.tight_layout()
    fig.savefig(plots_dir / "spotify_feature_distributions.png", dpi=150)
    plt.close(fig)

    correlation = spotify[numeric_features].corr()
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Spotify Audio Feature Correlation")
    fig.tight_layout()
    fig.savefig(plots_dir / "spotify_feature_correlation.png", dpi=150)
    plt.close(fig)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 1 and Phase 2 data profiling")
    parser.add_argument("--lastfm", type=Path, default=None)
    parser.add_argument("--spotify", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    result = run(arguments.lastfm, arguments.spotify)
    print(json.dumps(result, indent=2, ensure_ascii=False))
