# Phase 3 Data Cleaning Findings

## Last.fm cleaning

- Invalid timestamp rows are removed, while timestamp values are parsed for chronological operations.
- Exact duplicate listening events are removed only if present. Repeated listens with different timestamps are preserved.
- Artist and track names receive normalized and lowercase match keys for later integration.
- No blank artist or track names are present in the source snapshot.

## Spotify cleaning

- Exact duplicate rows are removed.
- Track IDs with multiple genre rows are consolidated into one track row.
- Multiple genres are preserved in a pipe-separated `track_genre` field.
- Numeric features outside their valid ranges are removed.
- Audio metadata is preserved without modifying raw source files.

## Outputs

The cleaned datasets are written to:

- `data/processed/clean_lastfm.csv`
- `data/processed/clean_track.csv`

The actual row counts and removal counts are recorded in `data/processed/phase3_cleaning_report.json`.
