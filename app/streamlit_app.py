from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import ARTIFACTS_DIR, PROJECT_ROOT
from src.recommendation.collaborative import (
    UserKNNModel,
    load_user_knn_model,
)
from src.recommendation.hybrid_recommender import recommend_hybrid
from src.recommendation.recommender import (
    RecommendationData,
    load_recommendation_data,
    recommend_similar_tracks,
    search_tracks,
)
from src.spotify_feature_engineering import NUMERICAL_FEATURES


USER_KNN_MODEL_PATH = ARTIFACTS_DIR / "user_knn_model.joblib"
SIMPLE_MODE = "Simple search"
HYBRID_MODE = "Hybrid (search + Last.fm listener)"

st.set_page_config(page_title="Music Recommendations")


@st.cache_resource
def load_data() -> RecommendationData:
    return load_recommendation_data(PROJECT_ROOT)


@st.cache_resource
def load_collaborative_model() -> UserKNNModel:
    return load_user_knn_model(USER_KNN_MODEL_PATH)


st.title("Music Recommendations")
st.write("Choose simple audio-based recommendations or a personalized hybrid.")

try:
    recommendation_data = load_data()
except FileNotFoundError:
    st.error(
        "Spotify recommendation data is not ready. Run the feature and clustering workflows first."
    )
    st.code(
        "python -m src.spotify_feature_engineering\n"
        "python -m src.kmeans_clustering"
    )
    st.stop()
except ValueError as error:
    st.error(f"Spotify recommendation data could not be loaded: {error}")
    st.stop()

recommendation_mode = st.radio(
    "Recommendation mode",
    [SIMPLE_MODE, HYBRID_MODE],
    horizontal=True,
)
collaborative_model: UserKNNModel | None = None
selected_user_id: str | None = None
content_weight = 0.5
if recommendation_mode == HYBRID_MODE:
    try:
        collaborative_model = load_collaborative_model()
    except FileNotFoundError:
        st.error(
            "The Last.fm model is not ready. Run Last.fm preparation, track matching, "
            "and recommendation evaluation first."
        )
        st.code(
            "python -m src.lastfm_preparation\n"
            "python -m src.lastfm_matching\n"
            "python -m src.recommendation.evaluation"
        )
        st.stop()
    except ValueError as error:
        st.error(f"The Last.fm model could not be loaded: {error}")
        st.stop()

    selected_user_id = st.selectbox(
        "Last.fm listener",
        collaborative_model.user_ids,
    )
    content_weight = st.slider(
        "Content-based influence",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1,
        help=(
            "0 uses listener preferences only; 1 uses audio-feature similarity only. "
            "Intermediate values blend both ranked lists."
        ),
    )
    st.caption(
        f"Recommendation blend: {content_weight:.0%} content-based · "
        f"{1.0 - content_weight:.0%} collaborative"
    )

query = st.text_input("Music name", placeholder="Enter a track name")
if query.strip():
    matches = search_tracks(query, recommendation_data.tracks)
    if matches.empty:
        st.error("No matching track was found. Try another name.")
    else:
        match_by_id = {
            str(row["track_id"]): row
            for _, row in matches.iterrows()
        }
        track_ids = list(match_by_id)
        if len(track_ids) > 1:
            def format_track_option(track_id: str) -> str:
                row = match_by_id[track_id]
                album_name = row.get("album_name")
                album_suffix = f" ({album_name})" if pd.notna(album_name) else ""
                return f"{row['track_name']} — {row['artists']}{album_suffix}"

            selected_track_id = st.selectbox(
                "Choose the correct track and artist",
                track_ids,
                format_func=format_track_option,
            )
        else:
            selected_track_id = track_ids[0]

        selected_track = match_by_id[selected_track_id]
        st.subheader("Selected track")
        st.write(f"**{selected_track['track_name']}** — {selected_track['artists']}")
        st.caption(f"Cluster {selected_track['cluster_id']}")

        display_features = [
            column
            for column in ("track_genre", *NUMERICAL_FEATURES)
            if column in selected_track.index
        ]
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        column: selected_track[column]
                        for column in display_features
                    }
                ]
            ),
            hide_index=True,
            width="stretch",
        )

        if recommendation_mode == SIMPLE_MODE:
            recommendations = recommend_similar_tracks(
                selected_track_id,
                recommendation_data,
                top_n=10,
            )
            st.subheader("Similar tracks")
            st.caption(
                "Recommendations are based on audio-feature distance within the "
                "selected track's K-Means cluster."
            )
            if recommendations.empty:
                st.info("There are no other tracks in this track's cluster.")
            else:
                st.dataframe(
                    recommendations[
                        ["track_name", "artists", "cluster_id", "distance"]
                    ],
                    hide_index=True,
                    width="stretch",
                )
        else:
            if collaborative_model is None or selected_user_id is None:
                st.error("Choose a Last.fm listener to use hybrid recommendations.")
                st.stop()
            recommendations = recommend_hybrid(
                selected_user_id,
                selected_track_id,
                recommendation_data,
                collaborative_model,
                top_n=10,
                content_weight=content_weight,
            )
            st.subheader("Hybrid recommendations")
            st.caption(
                "Rank-based fusion combines same-cluster audio similarity with tracks "
                "favored by similar Last.fm listeners. Lower branch rank means a "
                "stronger match; a dash means the track was suggested by only one branch."
            )
            if recommendations.empty:
                st.info(
                    "There are no unseen recommendations for this listener and track."
                )
            else:
                if recommendations["collaborative_rank"].isna().all():
                    st.info(
                        "This listener has no unseen Last.fm suggestions in the matched "
                        "catalog, so these results are based on audio similarity."
                    )
                elif recommendations["content_rank"].isna().all():
                    st.info(
                        "No same-cluster content suggestions are available; these results "
                        "are based on similar listeners."
                    )
                display_recommendations = recommendations[
                    [
                        "track_name",
                        "artists",
                        "cluster_id",
                        "content_rank",
                        "collaborative_rank",
                        "hybrid_score",
                    ]
                ].copy()
                for rank_column in ("content_rank", "collaborative_rank"):
                    display_recommendations[rank_column] = display_recommendations[
                        rank_column
                    ].map(
                        lambda rank: int(rank) if pd.notna(rank) else "—"
                    )
                st.dataframe(
                    display_recommendations,
                    hide_index=True,
                    width="stretch",
                )
