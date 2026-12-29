# Task 6 · Audio moment retrieval

[Official data, baseline and evaluation](https://dcase.community/challenge2026/task-audio-moment-retrieval-from-long-audio) · [Experiment log](../../docs/ideas-log.md)

Train coarse retrieval followed by boundary refinement. Compare with fixed windows on unseen long recordings using temporal overlap and recall.

1. Pin the organiser baseline and evaluator. Keep downloaded files under `data/task6/` at the repository root.
2. Reproduce the development score and record the exact split. Keep recordings from one source together where the protocol permits.
3. Run the proposed comparison on the same examples. Save per-example predictions locally under `runs/task6/` and report aggregate scores with the evaluator version.

## Follow-ups

- Mine hard negatives from the same recording and compare with random negatives. Test repeated events separately.
- Build a multiscale audio index and compare with dense scanning at fixed memory. Plot recall against query latency.
