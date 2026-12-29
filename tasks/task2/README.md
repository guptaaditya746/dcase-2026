# Task 2 · Noise-aware anomalous sound detection

[Official data, baseline and evaluation](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring) · [Experiment log](../../docs/ideas-log.md)

Train machine-specific normality models and a shared embedding detector. Compare detection under unseen noise conditions at fixed false-positive rates.

1. Pin the organiser baseline and evaluator. Keep downloaded files under `data/task2/` at the repository root.
2. Reproduce the development score and record the exact split. Keep recordings from one source together where the protocol permits.
3. Run the proposed comparison on the same examples. Save per-example predictions locally under `runs/task2/` and report aggregate scores with the evaluator version.

## Follow-ups

- Separate machine and background features using paired noise mixtures. Compare with plain augmentation on unseen machines.
- Adapt thresholds with normal development audio and compare with global calibration across noise levels. Track missed anomalies.
