# DCASE 2026 · seven independent studies

The default study is Task 2. Choose any other task with `export DCASE_TASK=1` through `7` before staging or replay. Set the same variable for both steps. Use separate input tables and output directories. Each metric below is an exploratory endpoint. Report the official task score separately.

## Task studies

### 1. [Heterogeneous audio classification](../tasks/task1/README.md)

Compare a hierarchical classifier with a flat classifier on source-disjoint clips. Measure the official hierarchical F-score and errors across branches. Count shared ancestors under the task taxonomy. Use the organiser’s modified hierarchy scorer. Group by recording source. Tune hierarchy loss weight over 0.1, 0.5, 1. [Official protocol](https://dcase.community/challenge2026/task-heterogeneous-audio-classification)

### 2. [Noise-aware anomalous sound detection](../tasks/task2/README.md)

Train machine-specific normality models and a shared embedding detector. Compare detection under unseen noise conditions at fixed false-positive rates. Check both full and partial AUC. Group by machine identity. Tune noise mixture probability over 0.1, 0.3, 0.5. [Official protocol](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring)

### 3. [Semantic acoustic imaging](../tasks/task3/README.md)

Compare spatial audio with audiovisual fusion on scene-disjoint recordings. Report localisation and class errors separately. Compute angular separation for matched sources. Report missed detections separately to prevent an easy-subset advantage. Group by recorded scene. Tune video dropout probability over 0.1, 0.3, 0.5. [Official protocol](https://dcase.community/challenge2026/task-semantic-acoustic-imaging-for-sound-event-localization-and-detection-from-spatial-audio-and-audiovisual-scenes)

### 4. [Spatial semantic segmentation](../tasks/task4/README.md)

Compare a spatial encoder with a channel-independent baseline on unseen rooms. Measure overlap by class. Divide overlap by union per class and inspect boundary lag on moving events. Group by room. Tune temporal window in frames over 1, 3, 5. [Official protocol](https://dcase.community/challenge2026/task-spatial-semantic-segmentation-of-sound-scenes)

### 5. [Audio-dependent question answering](../tasks/task5/README.md)

Compare an audio-conditioned model with text-only and shuffled-audio controls on held-out recordings. Break down answer scores by question type. Average correct answers on matched questions. Include shuffled clips to detect language shortcuts. Group by source recording. Tune retrieved segments over 1, 3, 5. [Official protocol](https://dcase.community/challenge2026/task-audio-dependent-question-answering)

### 6. [Audio moment retrieval](../tasks/task6/README.md)

Train coarse retrieval followed by boundary refinement. Compare with fixed windows on unseen long recordings using temporal overlap and recall. Divide the intersection duration by the union duration and count missing predictions as zero. Group by source recording. Tune retrieved windows over 2, 4, 8. [Official protocol](https://dcase.community/challenge2026/task-audio-moment-retrieval-from-long-audio)

### 7. [Domain-agnostic incremental audio classification](../tasks/task7/README.md)

Compare replay, fine-tuning and a frozen encoder across matched task orders. Measure final accuracy and forgetting. Average per-task accuracy after the final update. Report the largest past accuracy minus final accuracy for each task. Group by independent task sequence. Tune replay fraction over 0.05, 0.1, 0.2. [Official protocol](https://dcase.community/challenge2026/task-domain-agnostic-incremental-learning-for-audio-classification)

## First run · Task 2

**Does noise-aware normalisation preserve anomaly ranking?**

Proposed follow-up. Execution is pending. [Existing project](../README.md) · [Ideas and prior decisions](../docs/ideas-log.md) · [Learning notes](../NOTES.md)

## Reading and reproduction

Background noise can dominate reconstruction error. The task separates machine condition from acoustic interference. [Read the reference](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring)

Start with [the existing project entry point](../tasks/task2/README.md). Match its split, preprocessing, scorer and compute budget before changing one factor. Record the upstream revision, dataset version, reported value, reproduced value and difference. If the population or metric differs, report the two estimates separately.

## Comparison

| Choice | Proposed design |
| --- | --- |
| Reference | unmodified organiser baseline |
| Candidate | noise-normalised anomaly detector |
| Outcome | ROC AUC (higher is better) |
| Independent unit | machine identity |
| Development grid | noise mixture probability · 0.1, 0.3, 0.5 |

Train on permitted normal recordings. Keep machines and source clips together, then report each noise condition.

**Source fields.** machine ID, domain, recording ID, noise condition, anomaly label and score. Keep raw data in its authorised environment. Export only paired aggregate scores. Check missingness, duplicate IDs, group sizes, outliers, failed runs and split overlap before fitting. Keep the same cases across settings.

## Interview questions

**How is the endpoint calculated?** AUC is the probability that a random anomaly outranks a normal clip, with half credit for ties. Also report the official partial AUC.

**What could produce a misleading win?** A detector can recognise a recording environment. Compare across domains and keep augmentations of one recording together.

**Why compare in pairs?** For matched scores A and B, Var(B − A) = Var(A) + Var(B) − 2 Cov(A,B). Shared difficulty can reduce the variance of the difference. Equal group weights answer a different question from pooling all cases.

## Next decision

Check the original study criteria first. Freeze the setting on development scores. Inspect the held-out effect, its interval and the failure cases before accepting a change. Treat this replay as exploratory wherever the project specifies a different scorer, weighting or multiple-testing rule.

[Remote workflow](REMOTE.md) · [Machine-readable grid](study.json) · [Paper draft](manuscript.md)
