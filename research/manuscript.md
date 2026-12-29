# Acoustic anomaly detection — working manuscript

## Abstract

Background noise can dominate reconstruction error. The task separates machine condition from acoustic interference. We propose a paired study of noise-normalised anomaly detector against unmodified organiser baseline. The primary question is whether the change improves ROC AUC on unseen groups.

## Methods

Train on permitted normal recordings. Keep machines and source clips together, then report each noise condition. The proposed search varies noise mixture probability over 0.1, 0.3, 0.5. We select the best mean development gain, resolving ties by the listed order. Each machine identity contributes equally to the exploratory estimate.

AUC is the probability that a random anomaly outranks a normal clip, with half credit for ties. Also report the official partial AUC.

## Planned results

| Comparison | Independent groups | Reference | Candidate | Signed gain | Interval |
| --- | --- | --- | --- | --- | --- |
| ROC AUC | pending | pending | pending | pending | pending |

Figure 1 will show the held-out paired gain with a zero reference line. Report the study-specific checks alongside the [replay report](REMOTE.md). Keep synthetic controls separate from measured evidence.

## Limitations

A detector can recognise a recording environment. Compare across domains and keep augmentations of one recording together. The development search adds selection uncertainty. The group bootstrap conditions on the already selected setting. Report how many groups were available and whether confirmation used genuinely fresh data.

## Reference

[DCASE 2026 Task 2 protocol](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring)

## Task 2 formula checks

Three synthetic checks cover 22 clips. The harmonic score goes from 1 to 0 under reversal. A tie with the largest normal score reduced source AUC to 0.95 and pooled partial AUC to 0.75. This validates metric behavior on fixtures. Audio-model evaluation awaits the development split.

Cross-check ties and partial AUC against the organizers’ executable evaluator on released development predictions before comparing detectors.
