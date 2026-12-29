# Task 5 · Audio-dependent question answering

[Official data, baseline and evaluation](https://dcase.community/challenge2026/task-audio-dependent-question-answering) · [Experiment log](../../docs/ideas-log.md)

Compare an audio-conditioned model with text-only and shuffled-audio controls on held-out recordings. Break down answer scores by question type.

1. Pin the organiser baseline and evaluator. Keep downloaded files under `data/task5/` at the repository root.
2. Reproduce the development score and record the exact split. Keep recordings from one source together where the protocol permits.
3. Run the proposed comparison on the same examples. Save per-example predictions locally under `runs/task5/` and report aggregate scores with the evaluator version.

## Follow-ups

- Retrieve evidence segments before answering and compare with full-context inference under equal compute. Check evidence alignment.
- Construct matched clips with one event changed. Compare answer sensitivity against a question-only baseline and audit ambiguity.
