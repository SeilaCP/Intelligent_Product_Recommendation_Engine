from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.config import PROJECT_ROOT
from src.spotify_feature_engineering import (
    load_preprocessors,
    transform_track_features,
)


RANDOM_STATE = 42
CANDIDATE_K_VALUES = tuple(range(2, 11))
EXPERIMENT_N_INIT = 5
FINAL_N_INIT = 10
SILHOUETTE_SAMPLE_SIZE = 2000


def evaluate_candidate_clusters(
    feature_matrix: np.ndarray,
    candidate_k_values: tuple[int, ...] = CANDIDATE_K_VALUES,
    random_state: int = RANDOM_STATE,
    n_init: int = EXPERIMENT_N_INIT,
    silhouette_sample_size: int = SILHOUETTE_SAMPLE_SIZE,
) -> tuple[list[dict[str, float | int]], int, int]:
    if feature_matrix.ndim != 2 or feature_matrix.shape[0] < 3:
        raise ValueError("Clustering requires a 2D feature matrix with at least 3 tracks.")
    if not candidate_k_values or any(k < 2 or k >= len(feature_matrix) for k in candidate_k_values):
        raise ValueError("Candidate cluster counts must be between 2 and track_count - 1.")

    sample_size = min(silhouette_sample_size, len(feature_matrix))
    metrics: list[dict[str, float | int]] = []
    for cluster_count in candidate_k_values:
        model = KMeans(
            n_clusters=cluster_count,
            random_state=random_state,
            n_init=n_init,
        )
        labels = model.fit_predict(feature_matrix)
        silhouette = silhouette_score(
            feature_matrix,
            labels,
            sample_size=sample_size,
            random_state=random_state,
        )
        metrics.append(
            {
                "k": cluster_count,
                "inertia": float(model.inertia_),
                "silhouette_sampled": float(silhouette),
            }
        )

    inertias = np.asarray([float(metric["inertia"]) for metric in metrics])
    inertia_span = float(inertias.max() - inertias.min())
    if inertia_span == 0:
        elbow_scores = np.zeros(len(metrics), dtype=float)
    else:
        normalized_inertia = (inertias - inertias.min()) / inertia_span
        normalized_k = np.linspace(0.0, 1.0, len(metrics))
        linear_baseline = 1.0 - normalized_k
        elbow_scores = linear_baseline - normalized_inertia

    for metric, score in zip(metrics, elbow_scores, strict=True):
        metric["elbow_deviation"] = float(score)

    elbow_k = int(max(metrics, key=lambda metric: float(metric["elbow_deviation"]))["k"])
    selected_k = int(
        max(
            metrics,
            key=lambda metric: (
                float(metric["silhouette_sampled"]),
                -int(metric["k"]),
            ),
        )["k"]
    )
    return metrics, elbow_k, selected_k


def run(
    input_path: Path | None = None,
    artifacts_dir: Path | None = None,
    processed_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, object]:
    input_path = input_path or PROJECT_ROOT / "data" / "raw" / "spotify" / "clean_track.csv"
    artifacts_dir = artifacts_dir or PROJECT_ROOT / "artifacts"
    processed_dir = processed_dir or PROJECT_ROOT / "data" / "processed"
    reports_dir = reports_dir or PROJECT_ROOT / "reports"

    frame = pd.read_csv(input_path, low_memory=False)
    preprocessors = load_preprocessors(artifacts_dir)
    tracks, feature_matrix = transform_track_features(frame, preprocessors)
    metrics, elbow_k, selected_k = evaluate_candidate_clusters(feature_matrix)

    model = KMeans(
        n_clusters=selected_k,
        random_state=RANDOM_STATE,
        n_init=FINAL_N_INIT,
    )
    cluster_labels = model.fit_predict(feature_matrix)
    clustered_tracks = tracks.copy()
    clustered_tracks["cluster_id"] = cluster_labels

    centroid_frame = pd.DataFrame(
        model.cluster_centers_,
        columns=preprocessors.config.feature_columns,
    )
    centroid_frame.insert(0, "cluster_id", range(selected_k))

    processed_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    clustered_tracks.to_csv(processed_dir / "clean_track_clustered.csv", index=False)
    centroid_frame.to_csv(processed_dir / "cluster.csv", index=False)
    joblib.dump(model, artifacts_dir / "kmeans_model.joblib")

    report: dict[str, object] = {
        "random_state": RANDOM_STATE,
        "candidate_k_values": list(CANDIDATE_K_VALUES),
        "experiment_n_init": EXPERIMENT_N_INIT,
        "final_n_init": FINAL_N_INIT,
        "silhouette_sample_size": min(SILHOUETTE_SAMPLE_SIZE, len(feature_matrix)),
        "elbow_k": elbow_k,
        "selected_k": selected_k,
        "selection_rule": (
            "Choose the candidate with the highest sampled silhouette score; "
            "ties prefer fewer clusters. Record the inertia elbow independently."
        ),
        "candidate_metrics": metrics,
        "track_count": len(tracks),
        "feature_count": feature_matrix.shape[1],
        "cluster_sizes": {
            str(cluster_id): int(count)
            for cluster_id, count in enumerate(np.bincount(cluster_labels, minlength=selected_k))
        },
        "outputs": {
            "clustered_tracks": str(processed_dir / "clean_track_clustered.csv"),
            "centroids": str(processed_dir / "cluster.csv"),
            "model": str(artifacts_dir / "kmeans_model.joblib"),
        },
    }
    report_path = reports_dir / "kmeans_evaluation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["evaluation_report"] = str(report_path)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate K-Means cluster counts, fit the selected model, and export results."
    )
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--artifacts", type=Path, default=None)
    parser.add_argument("--processed", type=Path, default=None)
    parser.add_argument("--reports", type=Path, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    print(
        json.dumps(
            run(
                input_path=arguments.input,
                artifacts_dir=arguments.artifacts,
                processed_dir=arguments.processed,
                reports_dir=arguments.reports,
            ),
            indent=2,
        )
    )
