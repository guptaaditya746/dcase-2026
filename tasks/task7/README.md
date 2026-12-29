# Task 7 · Domain-agnostic incremental audio classification

[Official data, baseline and evaluation](https://dcase.community/challenge2026/task-domain-agnostic-incremental-learning-for-audio-classification) · [Experiment log](../../docs/ideas-log.md)

Compare replay, fine-tuning and a frozen encoder across matched task orders. Measure final accuracy and forgetting.

1. Pin the organiser baseline and evaluator. Keep downloaded files under `data/task7/` at the repository root.
2. Reproduce the development score and record the exact split. Keep recordings from one source together where the protocol permits.
3. Run the proposed comparison on the same examples. Save per-example predictions locally under `runs/task7/` and report aggregate scores with the evaluator version.

## Follow-ups

- Select diverse exemplars under equal byte budgets and compare with random replay across domain shifts. Report worst-class retention.
- Compare shared and incremental adapters without domain labels at inference. Measure accuracy, memory and forgetting over multiple orders.
