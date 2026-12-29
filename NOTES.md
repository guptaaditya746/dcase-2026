# DCASE 2026 · learning notes

## Research question

Which audio models still work when recording conditions, labels or tasks change?

This retrospective covers all seven tasks. Each task has its own data, protocol and score. The CPU demo calculates one local diagnostic per task on invented examples.

## Follow one example

Read [the implementation](src/dcase_2026/baseline.py) alongside the [demo output](results/demo.json). The [tests](tests/test_baseline.py) exercise a known result and an invalid input.

```mermaid
flowchart LR
    A["Labelled audio clips"] --> B["Task-specific diagnostics"] --> C["Seven separate reports"]
```

## What could make the result misleading?

A recording appearing in both training and validation can inflate performance. Track the original recording ID before slicing.

## Reproduction

Run the official baseline first. Preserve the task evaluator and report the published reference separately from the local reproduction. Keep evaluation labels out of model selection.
