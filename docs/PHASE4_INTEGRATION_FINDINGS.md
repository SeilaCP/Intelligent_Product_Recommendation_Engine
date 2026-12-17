# Phase 4 Track Integration Findings

## Matching approach

The integration pipeline uses normalized artist and track keys. It performs exact matching first and then fuzzy matching within artist candidates.

## Coverage

- Last.fm unique artist-track pairs: 117,669
- Spotify unique tracks: 89,740
- Exact matched pairs: 3,688
- Fuzzy matched pairs: 196
- Ambiguous pairs: 567
- Mapping rows: 4,851
- Matched Last.fm listening events: 64,193
- Listening-event coverage: 7.0165%
- Unique-pair coverage: 3.3008%

The resulting match coverage is low because many Last.fm releases and tracks are not present in the Spotify dataset or use materially different names.

## Mapping decisions

- A reusable mapping is saved in `track_mapping.csv`.
- Exact matches receive 100% confidence.
- Fuzzy matches use the average of artist and track similarity scores.
- Ambiguous matches are retained and explicitly flagged rather than guessed.
- Unmatched Last.fm tracks are retained for reporting but excluded from integrated Spotify-feature recommendations.

## Next step

Phase 5 can use this mapping to construct collaborative interaction features and matched item metadata. The low coverage should be reviewed before interpreting hybrid-model performance.
