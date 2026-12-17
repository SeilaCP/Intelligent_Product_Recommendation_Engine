from __future__ import annotations

import numpy as np

from src.kmeans_clustering import evaluate_candidate_clusters


def test_cluster_evaluation_returns_inertia_silhouette_and_selected_k() -> None:
    random = np.random.default_rng(42)
    feature_matrix = np.vstack(
        [
            random.normal(loc=0.0, scale=0.05, size=(20, 2)),
            random.normal(loc=2.0, scale=0.05, size=(20, 2)),
            random.normal(loc=4.0, scale=0.05, size=(20, 2)),
        ]
    )

    metrics, elbow_k, selected_k = evaluate_candidate_clusters(
        feature_matrix,
        candidate_k_values=(2, 3, 4),
        n_init=2,
        silhouette_sample_size=30,
    )

    assert [metric["k"] for metric in metrics] == [2, 3, 4]
    assert all(metric["inertia"] > 0 for metric in metrics)
    assert all(-1 <= metric["silhouette_sampled"] <= 1 for metric in metrics)
    assert selected_k == max(
        metrics,
        key=lambda metric: (metric["silhouette_sampled"], -metric["k"]),
    )["k"]
    assert elbow_k in (2, 3, 4)
