# Task 3 · Semantic acoustic imaging

[Official data, baseline and evaluation](https://dcase.community/challenge2026/task-semantic-acoustic-imaging-for-sound-event-localization-and-detection-from-spatial-audio-and-audiovisual-scenes) · [Experiment log](../../docs/ideas-log.md)

Compare spatial audio with audiovisual fusion on scene-disjoint recordings. Report localisation and class errors separately.

1. Pin the organiser baseline and evaluator. Keep downloaded files under `data/task3/` at the repository root.
2. Reproduce the development score and record the exact split. Keep recordings from one source together where the protocol permits.
3. Run the proposed comparison on the same examples. Save per-example predictions locally under `runs/task3/` and report aggregate scores with the evaluator version.

## Follow-ups

- Train with missing video and test occlusion against an audio-only baseline. Measure recovery by source visibility.
- Estimate spatial tracks over time and compare with frame-level predictions on overlapping sources. Count track switches and missed events.
