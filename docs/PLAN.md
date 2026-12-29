# First reproducible run

[DCASE 2026 archive](https://dcase.community/challenge2026/)

## 1. Prepare inputs

Choose one task from the table. Follow its official development-data terms and record the baseline revision, sample rate, split manifest and evaluator version.

## 2. Establish the reference

Run the official baseline first. Preserve the task evaluator and report the published reference separately from the local reproduction. Keep evaluation labels out of model selection.

## 3. Test one change

Start with the task-specific baseline and the first comparison for that task. Freeze the split and decision rule before inspecting final scores.

## 4. Report

Record the commit, upstream versions, seeds, hardware, runtime, paired measurements and failure cases in [results](../results/README.md). Link each completed experiment from the [ideas log](ideas-log.md).
