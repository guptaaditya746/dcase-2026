# Experiment Log

## Task 2 formula checks

Three synthetic checks cover 22 clips. The harmonic score goes from 1 to 0 under reversal. A tie with the largest normal score reduced source AUC to 0.95 and pooled partial AUC to 0.75. This validates metric behavior on fixtures. Audio-model evaluation awaits the development split.

Run `python scripts/test_section.py`. For real outputs use `python scripts/section_score.py scores.csv` with a header machine,section,clip,domain,label,score. Use source or target, normal or anomaly, and larger scores for anomalies. The [Task 2 equations](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring) pool anomalies across domains. Compare against domain-specific normals and the highest scoring tenth of pooled normals. Ties lose under the strict indicator. Combine all components by harmonic mean. The fixture uses integers 0 through 19 alternating target and source, then anomalies 20 and 21. Change 21 to 19 for the tie. Reverse all original scores for the failure case.

## Allocation closeout

The research step closed when the five-hour Codex allowance reached the reserved 5%. Slurm still had time available. One existing allocation served all eight studies. The work stopped before additional training.
