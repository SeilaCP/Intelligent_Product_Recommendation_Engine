from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.profiling import resolve_project_root


class PopularityRecommender:
    def __init__(self, catalog: pd.DataFrame) -> None:
        self.catalog = catalog[
            ["spotify_track_id", "track_index"]
        ].drop_duplicates()
        self.rankings: dict[str, pd.DataFrame] = {}

    def fit(self, train: pd.DataFrame) -> "PopularityRecommender":
        ranking = (
            train.groupby("spotify_track_id", as_index=False)
            .agg(
                total_play_count=("play_count", "sum"),
                unique_listeners=("user_id", "nunique"),
            )
        )
        ranking = ranking.merge(
            self.catalog,
            on="spotify_track_id",
            how="left",
        )

        for ranking_type in ("play_count", "unique_listeners"):
            ranking_column = (
                "total_play_count"
                if ranking_type == "play_count"
                else "unique_listeners"
            )
            ordered = ranking.sort_values(
                [ranking_column, "spotify_track_id"],
                ascending=[False, True],
            ).reset_index(drop=True)
            ordered["rank"] = range(1, len(ordered) + 1)
            self.rankings[ranking_type] = ordered

        return self

    def recommend(
        self,
        user_id: str,
        train: pd.DataFrame,
        ranking_type: str = "play_count",
        top_n: int = 10,
    ) -> list[str]:
        if ranking_type not in self.rankings:
            raise ValueError(
                f"Unknown ranking type '{ranking_type}'. "
                f"Choose from {sorted(self.rankings)}"
            )

        consumed = set(
            train.loc[train["user_id"] == user_id, "spotify_track_id"]
        )
        ranking = self.rankings[ranking_type]
        recommendations = [
            track_id
            for track_id in ranking["spotify_track_id"].tolist()
            if track_id not in consumed
        ]
        return recommendations[:top_n]

    def recommend_for_all_users(
        self,
        users: list[str],
        train: pd.DataFrame,
        ranking_type: str = "play_count",
        top_n: int = 10,
    ) -> dict[str, list[str]]:
        return {
            user_id: self.recommend(
                user_id,
                train,
                ranking_type=ranking_type,
                top_n=top_n,
            )
            for user_id in users
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train popularity baseline")
    parser.add_argument("--ranking", choices=["play_count", "unique_listeners"], default="play_count")
    parser.add_argument("--top-n", type=int, default=10)
    return parser.parse_args()


def run(ranking_type: str = "play_count", top_n: int = 10) -> dict:
    project_root = resolve_project_root()
    processed_dir = project_root / "data" / "processed"

    train = pd.read_csv(processed_dir / "train_interactions.csv")
    catalog = pd.read_csv(processed_dir / "track_indices.csv")

    recommender = PopularityRecommender(catalog).fit(train)
    users = sorted(train["user_id"].unique())
    recommendations = recommender.recommend_for_all_users(
        users,
        train,
        ranking_type=ranking_type,
        top_n=top_n,
    )

    ranking = recommender.rankings[ranking_type]
    ranking.to_csv(
        processed_dir / f"popularity_{ranking_type}_ranking.csv",
        index=False,
    )
    recommendation_rows = [
        {
            "ranking_type": ranking_type,
            "user_id": user_id,
            "rank": rank,
            "spotify_track_id": track_id,
        }
        for user_id, track_ids in recommendations.items()
        for rank, track_id in enumerate(track_ids, start=1)
    ]
    pd.DataFrame(recommendation_rows).to_csv(
        processed_dir / f"popularity_{ranking_type}_recommendations.csv",
        index=False,
    )

    report = {
        "model": "Popularity",
        "ranking_type": ranking_type,
        "top_n": top_n,
        "catalog_size": len(catalog),
        "ranked_track_count": len(ranking),
        "test_users": len(users),
        "output_rows": len(recommendation_rows),
    }
    return report


if __name__ == "__main__":
    arguments = parse_args()
    print(json.dumps(run(arguments.ranking, arguments.top_n), indent=2))
