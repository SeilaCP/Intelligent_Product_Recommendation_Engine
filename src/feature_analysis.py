from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_loader import resolve_project_root


NUMERIC_FEATURES = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "tempo",
    "loudness",
    "duration_ms",
]


def find_redundant_pairs(correlation: pd.DataFrame, threshold: float = 0.5) -> list[dict]:
    pairs = []
    columns = correlation.columns
    for left_index, left in enumerate(columns):
        for right in columns[left_index + 1:]:
            coefficient = float(correlation.loc[left, right])
            if abs(coefficient) >= threshold:
                pairs.append(
                    {
                        "feature_a": left,
                        "feature_b": right,
                        "correlation": round(coefficient, 4),
                    }
                )
    return sorted(pairs, key=lambda pair: abs(pair["correlation"]), reverse=True)


def run() -> dict:
    project_root = resolve_project_root()
    processed_dir = project_root / "data" / "processed"
    plots_dir = project_root / "reports" / "figures"
    plots_dir.mkdir(parents=True, exist_ok=True)

    item_features = pd.read_csv(processed_dir / "item_features.csv")
    interactions = pd.read_csv(processed_dir / "interactions.csv")

    numeric = item_features[NUMERIC_FEATURES]
    correlation = numeric.corr()
    redundant_pairs = find_redundant_pairs(correlation)

    numeric_summary = numeric.describe().T[
        ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
    ].round(4)
    numeric_summary.to_csv(processed_dir / "phase6_numeric_feature_summary.csv")

    genre_counts = (
        item_features["track_genre"]
        .fillna("")
        .str.split("|")
        .explode()
        .replace("", pd.NA)
        .dropna()
        .value_counts()
        .sort_values(ascending=False)
    )
    genre_summary = genre_counts.rename("track_count").rename_axis("genre").reset_index()
    genre_summary["track_percent"] = (
        genre_summary["track_count"] / len(item_features) * 100
    ).round(4)
    genre_summary.to_csv(processed_dir / "phase6_genre_summary.csv", index=False)

    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    for axis, feature in zip(axes.ravel(), NUMERIC_FEATURES):
        sns.histplot(numeric[feature].dropna(), bins=40, ax=axis)
        axis.set_title(feature)
    fig.suptitle("Mapped Track Numerical Feature Distributions", y=1.02)
    fig.tight_layout()
    fig.savefig(plots_dir / "phase6_audio_feature_distributions.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Mapped Track Numerical Feature Correlations")
    fig.tight_layout()
    fig.savefig(plots_dir / "phase6_feature_correlation.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(interactions["play_count"], bins=50, ax=axes[0])
    axes[0].set_title("Play Count Distribution")
    axes[0].set_xlabel("Play Count")
    axes[0].set_ylabel("User-Track Pairs")
    sns.histplot(interactions["interaction_strength"], bins=50, ax=axes[1])
    axes[1].set_title("Log-Transformed Interaction Strength")
    axes[1].set_xlabel("log1p(play_count)")
    axes[1].set_ylabel("User-Track Pairs")
    fig.tight_layout()
    fig.savefig(plots_dir / "phase6_interaction_distributions.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 7))
    genre_summary.head(20).sort_values("track_count").plot(
        kind="barh",
        x="genre",
        y="track_count",
        legend=False,
        ax=ax,
    )
    ax.set_title("Top Genres on Mapped Tracks")
    ax.set_xlabel("Mapped Tracks")
    ax.set_ylabel("Genre")
    fig.tight_layout()
    fig.savefig(plots_dir / "phase6_top_genres.png", dpi=150)
    plt.close(fig)

    report = {
        "numeric_feature_count": len(NUMERIC_FEATURES),
        "numeric_features": NUMERIC_FEATURES,
        "selected_numeric_features": NUMERIC_FEATURES,
        "genre_feature_count": int(genre_summary["genre"].nunique()),
        "all_genre_features_retained": True,
        "redundant_pairs_at_abs_correlation_0_5": redundant_pairs,
        "interaction_strength_summary": {
            "minimum": round(float(interactions["interaction_strength"].min()), 4),
            "median": round(float(interactions["interaction_strength"].median()), 4),
            "maximum": round(float(interactions["interaction_strength"].max()), 4),
        },
        "play_count_summary": {
            "minimum": int(interactions["play_count"].min()),
            "median": round(float(interactions["play_count"].median()), 4),
            "maximum": int(interactions["play_count"].max()),
        },
        "selection_decision": (
            "Retain all nine numerical audio features and all 92 observed genre columns "
            "for the initial model experiments. Highly correlated pairs, especially "
            "energy/loudness and energy/acousticness, provide complementary information "
            "and should be tested with model performance rather than removed by correlation alone."
        ),
    }

    with (processed_dir / "phase6_feature_analysis.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 6 feature analysis")
    return parser.parse_args()


if __name__ == "__main__":
    parse_args()
    print(json.dumps(run(), indent=2, ensure_ascii=False))
