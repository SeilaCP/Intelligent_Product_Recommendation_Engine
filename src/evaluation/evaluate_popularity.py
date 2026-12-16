from __future__ import annotations

import argparse
import json

import pandas as pd

from src.data.profiling import resolve_project_root
from src.evaluation.metrics import evaluate_rankings
from src.models.popularity import PopularityRecommender


def run(ranking_types: tuple[str, ...] = ("play_count", "unique_listeners")) -> dict:
    project_root = resolve_project_root()
    processed_dir = project_root / "data" / "processed"

    train = pd.read_csv(processed_dir / "train_interactions.csv")
    validation = pd.read_csv(processed_dir / "validation_evaluation_interactions.csv")
    catalog = pd.read_csv(processed_dir / "track_indices.csv")
    item_features = pd.read_csv(processed_dir / "item_features.csv")

    relevant_by_user = {
        user_id: set(frame["spotify_track_id"])
        for user_id, frame in validation.groupby("user_id")
    }
    users = sorted(relevant_by_user)
    recommender = PopularityRecommender(catalog).fit(train)

    results = {}
    for ranking_type in ranking_types:
        recommendations = recommender.recommend_for_all_users(
            users,
            train,
            ranking_type=ranking_type,
            top_n=10,
        )
        recommender.rankings[ranking_type].to_csv(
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
        metrics = evaluate_rankings(
            recommendations,
            relevant_by_user,
            item_features,
            catalog_size=len(catalog),
            k=10,
        )
        results[ranking_type] = metrics

    with (processed_dir / "popularity_validation_results.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(results, handle, indent=2)

    comparison = pd.DataFrame(
        [
            {
                "ranking_type": ranking_type,
                **metrics,
            }
            for ranking_type, metrics in results.items()
        ]
    )
    comparison.to_csv(
        processed_dir / "popularity_validation_comparison.csv",
        index=False,
    )
    return results


def parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate popularity baseline")
    parser.add_argument(
        "--ranking",
        choices=["play_count", "unique_listeners", "both"],
        default="both",
    )
    return parser


if __name__ == "__main__":
    arguments = parse_args().parse_args()
    ranking_types = (
        ("play_count", "unique_listeners")
        if arguments.ranking == "both"
        else (arguments.ranking,)
    )
    print(json.dumps(run(ranking_types), indent=2))
