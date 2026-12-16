# Project Flowchart

The diagram distinguishes the persistent source files, preprocessing stages, model-ready artifacts, implemented baseline, and planned models.

```mermaid
flowchart TD
    A["Last.fm event CSV<br/>914,887 rows"] --> B["Phase 1–2<br/>Profile + EDA"]
    C["Spotify track CSV<br/>113,999 rows"] --> B
    B --> B1["Data dictionary<br/>summary JSON<br/>EDA plots"]

    A --> D["Phase 3<br/>Clean Last.fm"]
    C --> E["Phase 3<br/>Clean Spotify<br/>dedupe IDs + preserve genres"]
    D --> D1["processed/clean_lastfm.csv"]
    E --> E1["processed/clean_track.csv"]

    D1 --> F["Phase 4<br/>Normalize artist/title<br/>exact then fuzzy match"]
    E1 --> F
    F --> F1["track_mapping.csv<br/>confidence + ambiguity flags"]

    D1 --> G["Phase 5<br/>Resolve unambiguous mapping<br/>aggregate user-track listens"]
    E1 --> H["Phase 5<br/>Audio scaling + genre encoding"]
    F1 --> G
    G --> G1["interactions.csv<br/>user/track index mappings"]
    H --> H1["item_features.csv<br/>item_feature_matrix.npz"]

    G1 --> I["Phase 6<br/>Distributions + correlations"]
    H1 --> I
    I --> I1["Feature summary<br/>selection findings"]

    D1 --> J["Phase 7<br/>Map raw events and split<br/>chronologically per user"]
    F1 --> J
    G1 --> J
    H1 --> J
    J --> J1["Train / validation / test<br/>interaction CSVs"]
    J --> J2["Train user-item CSR matrix"]
    J --> J3["Validation/test evaluation labels<br/>new-to-user + in train catalog"]

    J1 --> K["Popularity baseline<br/>play count and unique listeners"]
    J3 --> L["Validation evaluator<br/>Precision/Recall/NDCG/MAP<br/>coverage + genre diversity"]
    K --> L
    L --> L1["Measured popularity results"]

    J2 -. planned .-> M["Implicit ALS"]
    H1 -. planned .-> N["Content KNN"]
    J2 -. planned .-> O["LightFM + WARP"]
    H1 -. planned .-> O
    M -. planned comparison .-> P["Final model comparison<br/>test set held until selection"]
    N -. planned comparison .-> P
    O -. planned comparison .-> P
    L1 -. baseline .-> P

    P -. later application stage .-> Q["Streamlit recommendation app"]
```

## Flow explanation

1. Existing CSV snapshots are profiled without modifying them.
2. Cleaning creates separate processed copies, consolidates Spotify duplicate IDs, and retains Last.fm repeat listens.
3. Integration creates an auditable mapping between Last.fm MBIDs/names and Spotify track IDs.
4. Feature engineering yields user-track interactions and audio/genre item features.
5. Feature analysis documents distributions and correlations; correlated features are not automatically discarded.
6. The current data-preparation step maps raw listening events and splits them chronologically before user-track aggregation.
7. The popularity model is fitted only on training interactions and scored against validation labels.
8. ALS, KNN, LightFM, full comparison, and Streamlit are future steps, not completed components.
