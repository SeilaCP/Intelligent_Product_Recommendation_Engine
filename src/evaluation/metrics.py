from __future__ import annotations

import itertools
import math

import pandas as pd


def precision_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    if k == 0:
        return 0.0
    hits = sum(track_id in relevant for track_id in recommended[:k])
    return hits / k


def recall_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(track_id in relevant for track_id in recommended[:k])
    return hits / len(relevant)


def ndcg_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    dcg = 0.0
    for rank, track_id in enumerate(recommended[:k], start=1):
        if track_id in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )
    return dcg / idcg if idcg else 0.0


def average_precision_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, track_id in enumerate(recommended[:k], start=1):
        if track_id in relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / min(len(relevant), k)


def catalog_coverage(recommendations: dict[str, list[str]], catalog_size: int) -> float:
    if catalog_size == 0:
        return 0.0
    recommended_tracks = {
        track_id
        for track_ids in recommendations.values()
        for track_id in track_ids
    }
    return len(recommended_tracks) / catalog_size


def genre_diversity(
    recommendations: dict[str, list[str]],
    item_features: pd.DataFrame,
    k: int,
) -> float:
    genre_lookup = {
        row.spotify_track_id: {
            genre.strip()
            for genre in str(row.track_genre).split("|")
            if genre.strip()
        }
        for row in item_features.itertuples(index=False)
    }
    user_scores = []

    for track_ids in recommendations.values():
        track_ids = track_ids[:k]
        pair_scores = []
        for left, right in itertools.combinations(track_ids, 2):
            left_genres = genre_lookup.get(left, set())
            right_genres = genre_lookup.get(right, set())
            union = left_genres | right_genres
            similarity = len(left_genres & right_genres) / len(union) if union else 0.0
            pair_scores.append(1.0 - similarity)
        if pair_scores:
            user_scores.append(sum(pair_scores) / len(pair_scores))

    return sum(user_scores) / len(user_scores) if user_scores else 0.0


def evaluate_rankings(
    recommendations: dict[str, list[str]],
    relevant_by_user: dict[str, set[str]],
    item_features: pd.DataFrame,
    catalog_size: int,
    k: int = 10,
) -> dict:
    precision_scores = []
    recall_scores = []
    ndcg_scores = []
    average_precision_scores = []

    for user_id, recommended in recommendations.items():
        relevant = relevant_by_user.get(user_id, set())
        precision_scores.append(precision_at_k(recommended, relevant, k))
        recall_scores.append(recall_at_k(recommended, relevant, k))
        ndcg_scores.append(ndcg_at_k(recommended, relevant, k))
        average_precision_scores.append(
            average_precision_at_k(recommended, relevant, k)
        )

    return {
        f"precision_at_{k}": sum(precision_scores) / len(precision_scores) if precision_scores else 0.0,
        f"recall_at_{k}": sum(recall_scores) / len(recall_scores) if recall_scores else 0.0,
        f"ndcg_at_{k}": sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else 0.0,
        f"map_at_{k}": sum(average_precision_scores) / len(average_precision_scores) if average_precision_scores else 0.0,
        "catalog_coverage": catalog_coverage(recommendations, catalog_size),
        "diversity": genre_diversity(recommendations, item_features, k),
        "evaluated_users": len(recommendations),
    }
