# Phase 7 Data Preparation Findings

## Split protocol

- Split type: chronological within each user on mapped raw listening events
- Timestamp field: event `timestamp`
- Events are split before aggregating user-track interaction counts.
- Target proportions: 70% train, 15% validation, 15% test
- Users: 47
- Candidate catalog: 3,166 Spotify tracks

## Generated event splits

- Mapped raw events: 52,689
- Training events: 36,933
- Validation events: 7,878
- Test events: 7,878

After aggregation within each split:

- Training user-track rows: 6,195
- Validation user-track rows: 2,638
- Test user-track rows: 2,414
- Validation ranking labels: 735
- Test ranking labels: 779
- Validation new-to-user interactions: 966
- Test new-to-user interactions: 1,041
- Cold-start validation rows outside the training-observed collaborative catalog: 231
- Cold-start test rows outside the training-observed collaborative catalog: 262

## Training matrix

- Shape: 47 × 3,166
- Non-zero interactions: 6,195

## Chronology and repeated listening

The earliest validation and test event for each user follows that user's latest training event. There are zero timestamp boundary violations.

Repeated listens can cause the same user-track pair to occur in multiple event splits. These are retained in the split interaction files but excluded from ranking relevance when the user already listened to that track during training. This makes the evaluation target new-to-user recommendations rather than repeat-listen prediction.

The candidate catalog remains fixed at 3,166 items. Collaborative ranking evaluation excludes holdout tracks absent from the training-observed catalog; those cold-start rows are reported separately. Missing interactions are treated as unknown rather than negative feedback.
