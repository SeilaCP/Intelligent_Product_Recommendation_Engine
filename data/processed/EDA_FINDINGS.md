# Phase 1 and Phase 2 Findings

## Last.fm

- The listening-history file contains 914,887 events from 47 users.
- It covers 14,949 unique artist names and 101,415 unique track names.
- The timestamp range is 2005-02-14 11:21:05 through 2009-06-19 16:41:48.
- The file has no missing essential values and no exact duplicate events.
- Activity is highly uneven: the median user has 11,950 listening events, while the mean is 19,465.68 and the maximum is 86,745.
- Kanye West is the most frequent artist. The most frequent track is `See You In My Nightmares` by Kanye West.
- Listening events are heavily concentrated in a small number of tracks, with a long tail of infrequently heard tracks.

## Spotify

- The Spotify file contains 113,999 rows and 114 genre labels.
- The catalog has 89,740 unique track IDs, so track IDs are not unique across all rows and 24,259 rows have duplicate track IDs.
- There are no missing values in the Spotify columns.
- Popularity ranges from 0 to 100, with a median of 35.
- Duration ranges from 8,586 ms to 5,237,295 ms, with a median of 212,906 ms.
- Danceability, energy, and valence have broad distributions near the 0–1 range.
- Genre is a single-label column in this dataset, unlike the multi-label genre structure assumed in the project specification.

## Data-quality implications

- No cleaning is required for missing essential values in the current files.
- Spotify duplicate track IDs and multiple genre rows require review before integration or catalog deduplication.
- Repeated listening events in Last.fm should be preserved because they can represent real repeated listens.
- Last.fm has only 47 users, while the Spotify catalog is much larger, so data sparsity and evaluation splits must be handled carefully.
