# Ideas log (DCASE 2026)

## To try

Run each task independently using its linked official evaluator. Compare on matched splits and report uncertainty across recordings or task orders.

### Task 1 · [Heterogeneous audio classification](../tasks/task1/README.md)

- Compare a hierarchical classifier with a flat classifier on source-disjoint clips. Measure the official hierarchical F-score and errors across branches.
- Train a teacher on mixed sources and distil it into a compact student. Compare accuracy and latency with single-source training.
- Calibrate coarse versus fine predictions on noisy labels. Test on held-out sources and report precision by hierarchy depth.

### Task 2 · [Noise-aware anomalous sound detection](../tasks/task2/README.md)

- Train machine-specific normality models and a shared embedding detector. Compare detection under unseen noise conditions at fixed false-positive rates.
- Separate machine and background features using paired noise mixtures. Compare with plain augmentation on unseen machines.
- Adapt thresholds with normal development audio and compare with global calibration across noise levels. Track missed anomalies.

### Task 3 · [Semantic acoustic imaging](../tasks/task3/README.md)

- Compare spatial audio with audiovisual fusion on scene-disjoint recordings. Report localisation and class errors separately.
- Train with missing video and test occlusion against an audio-only baseline. Measure recovery by source visibility.
- Estimate spatial tracks over time and compare with frame-level predictions on overlapping sources. Count track switches and missed events.

### Task 4 · [Spatial semantic segmentation](../tasks/task4/README.md)

- Compare a spatial encoder with a channel-independent baseline on unseen rooms. Measure overlap by class.
- Train with geometry-aware augmentation and test on held-out microphone layouts. Compare boundaries with ordinary audio augmentation.
- Evaluate temporal smoothing against independent masks on moving sources. Report overlap and onset lag.

### Task 5 · [Audio-dependent question answering](../tasks/task5/README.md)

- Compare an audio-conditioned model with text-only and shuffled-audio controls on held-out recordings. Break down answer scores by question type.
- Retrieve evidence segments before answering and compare with full-context inference under equal compute. Check evidence alignment.
- Construct matched clips with one event changed. Compare answer sensitivity against a question-only baseline and audit ambiguity.

### Task 6 · [Audio moment retrieval](../tasks/task6/README.md)

- Train coarse retrieval followed by boundary refinement. Compare with fixed windows on unseen long recordings using temporal overlap and recall.
- Mine hard negatives from the same recording and compare with random negatives. Test repeated events separately.
- Build a multiscale audio index and compare with dense scanning at fixed memory. Plot recall against query latency.

### Task 7 · [Domain-agnostic incremental audio classification](../tasks/task7/README.md)

- Compare replay, fine-tuning and a frozen encoder across matched task orders. Measure final accuracy and forgetting.
- Select diverse exemplars under equal byte budgets and compare with random replay across domain shifts. Report worst-class retention.
- Compare shared and incremental adapters without domain labels at inference. Measure accuracy, memory and forgetting over multiple orders.

## Tried: worked

No benchmark runs yet. Record the idea, score change, uncertainty and run link here.

## Tried: did not work (and why)

No failed experiments recorded. Include failures and inconclusive comparisons with the evidence and next decision.

## Task 2 formula checks

Three synthetic checks cover 22 clips. The harmonic score goes from 1 to 0 under reversal. A tie with the largest normal score reduced source AUC to 0.95 and pooled partial AUC to 0.75. This validates metric behavior on fixtures. Audio-model evaluation awaits the development split.

Cross-check ties and partial AUC against the organizers’ executable evaluator on released development predictions before comparing detectors.
