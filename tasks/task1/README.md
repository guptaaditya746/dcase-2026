# Task 1 · Heterogeneous audio classification

[Official data, baseline and evaluation](https://dcase.community/challenge2026/task-heterogeneous-audio-classification) · [Experiment log](../../docs/ideas-log.md)

Compare a hierarchical classifier with a flat classifier on source-disjoint clips. Measure the official hierarchical F-score and errors across branches.

1. Pin the organiser baseline and evaluator. Keep downloaded files under `data/task1/` at the repository root.
2. Reproduce the development score and record the exact split. Keep recordings from one source together where the protocol permits.
3. Run the proposed comparison on the same examples. Save per-example predictions locally under `runs/task1/` and report aggregate scores with the evaluator version.

## Follow-ups

- Train a teacher on mixed sources and distil it into a compact student. Compare accuracy and latency with single-source training.
- Calibrate coarse versus fine predictions on noisy labels. Test on held-out sources and report precision by hierarchy depth.
