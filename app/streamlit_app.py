from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import PROJECT_ROOT
from src.recommendation.recommender import (
    RecommendationData,
    load_recommendation_data,
    recommend_similar_tracks,
    search_tracks,
)
from src.spotify_feature_engineering import NUMERICAL_FEATURES


st.set_page_config(page_title="Music Recommendations")


@st.cache_resource
def load_data() -> RecommendationData:
    return load_recommendation_data(PROJECT_ROOT)


st.title("Music Recommendations")
st.write("Find a track and discover similar songs from its cluster.")

try:
    recommendation_data = load_data()
except FileNotFoundError:
    st.error(
        "Recommendation data is not ready yet. Run the clustering workflow first: "
        "`python -m src.kmeans_clustering`."
    )
    st.stop()
except ValueError as error:
    st.error(f"Recommendation data could not be loaded: {error}")
    st.stop()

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

        recommendations = recommend_similar_tracks(
            selected_track_id,
            recommendation_data,
            top_n=10,
        )
        st.subheader("Similar tracks")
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
