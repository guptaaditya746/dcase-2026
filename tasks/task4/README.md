# Task 4 · Spatial semantic segmentation

[Official data, baseline and evaluation](https://dcase.community/challenge2026/task-spatial-semantic-segmentation-of-sound-scenes) · [Experiment log](../../docs/ideas-log.md)

Compare a spatial encoder with a channel-independent baseline on unseen rooms. Measure overlap by class.

1. Pin the organiser baseline and evaluator. Keep downloaded files under `data/task4/` at the repository root.
2. Reproduce the development score and record the exact split. Keep recordings from one source together where the protocol permits.
3. Run the proposed comparison on the same examples. Save per-example predictions locally under `runs/task4/` and report aggregate scores with the evaluator version.

## Follow-ups

- Train with geometry-aware augmentation and test on held-out microphone layouts. Compare boundaries with ordinary audio augmentation.
- Evaluate temporal smoothing against independent masks on moving sources. Report overlap and onset lag.
