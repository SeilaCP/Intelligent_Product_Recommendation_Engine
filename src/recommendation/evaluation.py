from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, PROCESSED_DATA_DIR, PROJECT_ROOT, REPORTS_DIR
from src.recommendation.collaborative import (
    UserKNNModel,
    build_user_knn_model,
    recommend_user_tracks,
    save_user_knn_model,
)
from src.recommendation.hybrid_recommender import (
    deduplicate_track_variants,
    fuse_ranked_recommendations,
)
from src.recommendation.recommender import (
    RecommendationData,
    load_recommendation_data,
    recommend_similar_tracks,
)


DEFAULT_MATCHED_INTERACTIONS_PATH = (
    PROCESSED_DATA_DIR / "lastfm_user_track_spotify.csv"
)
DEFAULT_MODEL_PATH = ARTIFACTS_DIR / "user_knn_model.joblib"
DEFAULT_REPORT_PATH = REPORTS_DIR / "hybrid_evaluation.json"
DEFAULT_RANDOM_STATE = 42
DEFAULT_TOP_N = 10
DEFAULT_CONTENT_WEIGHT = 0.5


def leave_one_out_split(
    interactions: pd.DataFrame,
    random_state: int = DEFAULT_RANDOM_STATE,
    test_fraction: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required_columns = {"track_id", "user_id"}
    missing_columns = sorted(required_columns - set(interactions.columns))
    if missing_columns:
        raise ValueError(f"Missing evaluation columns: {missing_columns}")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between zero and one.")

    source = interactions.copy()
    if "user_suspicious" in source.columns:
        suspicious = source["user_suspicious"].map(_parse_boolean)
        source = source.loc[~suspicious].copy()
    source["user_id"] = source["user_id"].astype(str)
    source["track_id"] = source["track_id"].astype(str)
    source = source.drop_duplicates(["user_id", "track_id"]).reset_index(drop=True)

    eligible = [
        user_id
        for user_id, group in source.groupby("user_id", sort=True)
        if group["track_id"].nunique() >= 2
    ]
    if len(eligible) < 2:
        raise ValueError(
            "Evaluation requires at least two non-suspicious users with multiple tracks."
        )

    random = np.random.default_rng(random_state)
    test_indices: list[int] = []
    for user_id in eligible:
        user_indices = source.index[source["user_id"].eq(user_id)].to_numpy()
        holdout_count = min(
            len(user_indices) - 1,
            max(1, math.ceil(len(user_indices) * test_fraction)),
        )
        test_indices.extend(
            random.choice(user_indices, size=holdout_count, replace=False).tolist()
        )
    test = source.loc[test_indices].copy().reset_index(drop=True)
    train = source.drop(index=test_indices).copy().reset_index(drop=True)
    if set(zip(train["user_id"], train["track_id"])) & set(
        zip(test["user_id"], test["track_id"])
    ):
        raise RuntimeError("Training and test interaction pairs overlap.")
    return train, test


def _parse_boolean(value: object) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().casefold()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no", ""}:
        return False
    raise ValueError(f"Unrecognized user_suspicious value: {value!r}")


def _rank_metrics(
    recommendations: list[str],
    relevant_track_ids: set[str],
    top_n: int,
) -> dict[str, float]:
    top_recommendations = recommendations[:top_n]
    relevance = [
        1 if track_id in relevant_track_ids else 0
        for track_id in top_recommendations
    ]
    hits = sum(relevance)
    precision = hits / top_n
    recall = hits / len(relevant_track_ids) if relevant_track_ids else 0.0
    dcg = sum(
        relevant / math.log2(rank + 1)
        for rank, relevant in enumerate(relevance, start=1)
    )
    ideal_relevant = min(len(relevant_track_ids), top_n)
    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant + 1)
    )
    ndcg = dcg / ideal_dcg if ideal_dcg else 0.0
    return {
        f"precision@{top_n}": precision,
        f"recall@{top_n}": recall,
        f"ndcg@{top_n}": ndcg,
    }


def _content_recommendations(
    seed_track_id: str,
    seen_track_ids: set[str],
    recommendation_data: RecommendationData,
    top_n: int,
) -> pd.DataFrame:
    candidate_limit = min(
        len(recommendation_data.tracks),
        top_n + len(seen_track_ids),
    )
    recommendations = recommend_similar_tracks(
        seed_track_id,
        recommendation_data,
        top_n=max(1, candidate_limit),
    )
    return recommendations.loc[
        ~recommendations["track_id"].astype(str).isin(seen_track_ids)
    ].head(top_n).reset_index(drop=True)


def evaluate_recommendation_models(
    interactions: pd.DataFrame,
    recommendation_data: RecommendationData,
    top_n: int = DEFAULT_TOP_N,
    random_state: int = DEFAULT_RANDOM_STATE,
    content_weight: float = DEFAULT_CONTENT_WEIGHT,
    test_fraction: float = 0.2,
) -> dict[str, object]:
    if top_n < 1:
        raise ValueError("top_n must be greater than zero.")
    if not 0.0 <= content_weight <= 1.0:
        raise ValueError("content_weight must be between zero and one.")
    train, test = leave_one_out_split(
        interactions,
        random_state=random_state,
        test_fraction=test_fraction,
    )
    model = build_user_knn_model(train, exclude_suspicious=True)
    per_user: list[dict[str, object]] = []
    metric_names = ("content_based", "collaborative", "hybrid")

    for user_id, relevant_rows in test.groupby("user_id", sort=True):
        user_history = train.loc[train["user_id"].astype(str).eq(str(user_id))]
        if user_history.empty:
            continue
        seen_track_ids = set(user_history["track_id"].astype(str))
        seed_track_id = sorted(seen_track_ids)[0]
        content = _content_recommendations(
            seed_track_id,
            seen_track_ids,
            recommendation_data,
            top_n,
        )
        content = deduplicate_track_variants(
            content,
            recommendation_data.tracks,
        )
        collaborative = recommend_user_tracks(
            model,
            str(user_id),
            top_n=top_n,
        )
        collaborative = deduplicate_track_variants(
            collaborative,
            recommendation_data.tracks,
        )
        hybrid = fuse_ranked_recommendations(
            content,
            collaborative,
            top_n=top_n,
            content_weight=content_weight,
        )
        hybrid = deduplicate_track_variants(hybrid, recommendation_data.tracks)
        relevant = set(relevant_rows["track_id"].astype(str))
        branch_recommendations = {
            "content_based": content["track_id"].astype(str).tolist(),
            "collaborative": collaborative["track_id"].astype(str).tolist(),
            "hybrid": hybrid["track_id"].astype(str).tolist(),
        }
        per_user.append(
            {
                "user_id": str(user_id),
                "seed_track_id": seed_track_id,
                "held_out_track_ids": sorted(relevant),
                "metrics": {
                    name: _rank_metrics(
                        branch_recommendations[name],
                        relevant,
                        top_n,
                    )
                    for name in metric_names
                },
            }
        )
    if not per_user:
        raise ValueError("No users could be evaluated after creating the holdout split.")

    metric_keys = (
        f"precision@{top_n}",
        f"recall@{top_n}",
        f"ndcg@{top_n}",
    )
    aggregate_metrics = {
        name: {
            key: sum(float(row["metrics"][name][key]) for row in per_user)
            / len(per_user)
            for key in metric_keys
        }
        for name in metric_names
    }
    return {
        "evaluation_protocol": (
            "Random per-user holdout of complete user-track pairs. KNN is fitted "
            "only on training interactions; content seeds come from each user's "
            "training history. Recommendations exclude that user's training tracks. "
            "Flagged users are excluded."
        ),
        "random_state": random_state,
        "test_fraction": test_fraction,
        "top_n": top_n,
        "content_weight": content_weight,
        "users_evaluated": len(per_user),
        "train_interaction_pairs": len(train),
        "test_interaction_pairs": len(test),
        "train_test_pair_overlap": 0,
        "metrics_macro_average": aggregate_metrics,
        "per_user": per_user,
        "warning": (
            "This dataset is too small for reliable performance conclusions; "
            "treat these metrics as a pipeline smoke test."
        ),
    }


def run(
    interactions_path: Path = DEFAULT_MATCHED_INTERACTIONS_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, object]:
    if not interactions_path.is_file():
        raise FileNotFoundError(
            f"Matched Last.fm interactions not found: {interactions_path}. "
            "Run python -m src.lastfm_matching first."
        )
    interactions = pd.read_csv(interactions_path, low_memory=False)
    full_model = build_user_knn_model(interactions, exclude_suspicious=True)
    save_user_knn_model(full_model, model_path)

    recommendation_data = load_recommendation_data(project_root)
    evaluation = evaluate_recommendation_models(
        interactions,
        recommendation_data,
    )
    report: dict[str, object] = {
        "matched_interactions_file": str(interactions_path),
        "collaborative_model": {
            "algorithm": "user_based_knn_cosine_similarity",
            "neighbor_count": full_model.neighbor_count,
            "user_count": len(full_model.user_ids),
            "track_count": len(full_model.track_ids),
            "excluded_suspicious_users": list(
                full_model.excluded_suspicious_users
            ),
            "artifact": str(model_path),
        },
        **evaluation,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_file"] = str(report_path)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train user-based KNN and evaluate all recommendation branches."
    )
    parser.add_argument("--interactions", type=Path, default=DEFAULT_MATCHED_INTERACTIONS_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    print(
        json.dumps(
            run(
                interactions_path=arguments.interactions,
                model_path=arguments.model,
                report_path=arguments.report,
                project_root=arguments.project_root,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )
