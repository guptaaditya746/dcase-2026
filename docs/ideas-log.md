# Ideas log (DCASE 2026)

## To try

The repo has no trained audio model yet. So the first job is to do one real task from start to end. That task is Task 2 (find broken machine sounds using only normal sounds for training). It fits our machine: the data is about 8 GB, the labels of the evaluation set are public in the [official evaluator](https://github.com/nttcslab/dcase2026_task2_evaluator), and there is a public [ranking](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring-results). The challenge closed on 15 June 2026, so our numbers are "after the challenge" numbers, not a submission. Ideas are in priority order. Hours are rough guesses, not measurements. Tasks 1, 3 and 4 are parked (the [Task 1](https://dcase.community/challenge2026/task-heterogeneous-audio-classification) evaluation labels are not released).

**Rule for all Task 2 ideas.** Choose settings on the development set only. Freeze them. Then score the evaluation set once. The evaluation labels are public, so it is easy to cheat by accident.

### 1. Reproduce the official Task 2 baseline and scorer on real data (size: medium, GPU, 3-5 h)
**Why:** The repo's scorer counts ties as misses and does not standardise the partial AUC. The official evaluator uses scikit-learn `roc_auc_score` with `max_fpr=0.1`. Without a correct scorer and baseline, no later number means anything.

**Plan:**
1. Download the [development](https://zenodo.org/records/19336329), [additional training](https://zenodo.org/records/20151556) and [evaluation](https://zenodo.org/records/20437238) sets (licence CC BY-NC-SA 4.0, do not commit audio). Use `dev_ToyCar_r2.zip` for ToyCar.
2. Replace our scorer with a copy of the official evaluator logic, or call the evaluator directly. Sub-steps: update the tie test; add a test that our output equals the official output on the same CSV.
3. Run the [official autoencoder baseline](https://github.com/nttcslab/dcase2023_task2_baseline_ae), both MSE and Mahalanobis modes, 5 seeds.
4. Write score and decision CSVs in the [submission format](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring#submission). Score them.

**Decision:** Works if the 5-seed mean is within 1.5 points of the published scores. Development: about 56.66 (MSE) and 57.66 (Mahalanobis), as listed in the [MERL report](https://www.merl.com/publications/docs/TR2026-100.pdf). Evaluation: 59.80 and 54.76 on the [results page](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring-results). If not, report the gap and find the cause before idea 2.

**Chart:** Per-machine dot plot of source AUC, target AUC and pAUC, ours (with seed range) next to the published value.

**Interview angle:** AUC, partial AUC, harmonic mean, and why you reproduce a baseline first.

**Sources:** [task page](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring), [evaluator](https://github.com/nttcslab/dcase2026_task2_evaluator), [task paper](https://arxiv.org/abs/2606.01578)

### 2. Frozen pretrained audio encoders with nearest-neighbour scoring (size: large, GPU, 8-10 h)
**Why:** This is the move from a toy baseline to a competitive system. Strong 2026 reports use encoders such as BEATs and EAT, then measure the distance from a test clip to the normal training clips. The best evaluation score was 70.24, against 59.80 for the baseline.

**Plan:**
1. Take BEATs and EAT (check that each is on the allowed list on the task page). Save embeddings to disk once, so later tests are fast.
2. Score = distance to the nearest normal training clip. No training.
3. Sub-step: choose the encoder layer and the pooling (mean, pooling that favours unusual frames, one memory bank per frequency band).
4. Sub-step: fix the source/target imbalance (990 vs 10 clips) with [local-density score normalisation](https://arxiv.org/abs/2509.10951) or with oversampling of the target clips.
5. Sub-step: combine the two encoders by averaging normalised scores. Do not normalise with test-set statistics.

**Decision:** Works if the frozen configuration beats the idea 1 baseline by at least 3 points of official score on development, and the 95% interval of the paired difference (bootstrap over test clips, resampled inside each machine, domain and label) is above 0. Then score evaluation once. For context, one [frozen-encoder report](https://dcase.community/documents/challenge2026/technical_reports/DCASE2026_Moradi_97_t2.pdf) got 62.35 on development.

**Chart:** Heatmap of official score: encoder layer (rows) by pooling and normalisation (columns).

**Interview angle:** Transfer learning, embedding-based anomaly detection, and class imbalance without labels.

**Sources:** [MERL report](https://www.merl.com/publications/docs/TR2026-100.pdf), [WHU report](https://dcase.community/documents/challenge2026/technical_reports/DCASE2026_Huang_45_t2.pdf), [Moradi report](https://dcase.community/documents/challenge2026/technical_reports/DCASE2026_Moradi_97_t2.pdf), [local density](https://arxiv.org/abs/2509.10951)

### 3. Does the far microphone really help? (size: medium, GPU, 4-6 h)
**Why:** Two-channel audio (near and far microphone) is new in 2026, and the baseline uses only the near one. This is the "noise-aware" point of the task. It builds on idea 2.

**Plan:**
1. Keep the idea 2 encoder and scoring fixed. Change only the input.
2. Compare: near only; near minus far; spectral subtraction with far as the noise estimate; Wiener filter with far as the noise estimate.
3. Sub-step: add a small learned filter trained on simulated two-channel noise from allowed noise sets, if time is left.
4. Sub-step: report results separately for emulated ("Emu") and real recordings (only fan and ToyCar are not marked emulated).

**Decision:** Works if the best two-channel input beats near-only by at least 1.5 points on development with a paired bootstrap interval above 0, and does not lose more than 3 points on any single machine.

**Chart:** Per-machine bar chart of the change against near-only, one bar per method, with intervals.

**Interview angle:** Signal processing before deep learning: noise reference, Wiener filtering, controlled ablation.

**Sources:** [task page](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring), [Moradi report](https://dcase.community/documents/challenge2026/technical_reports/DCASE2026_Moradi_97_t2.pdf), [WHU report](https://dcase.community/documents/challenge2026/technical_reports/DCASE2026_Huang_45_t2.pdf)

### 4. Fine-tune the encoder with LoRA using machine labels and attributes (size: large, GPU, 6-10 h)
**Why:** Top teams often fine-tune. In the MERL table, fine-tuning raised some encoders (BEATs 60.28 to 61.40) and slightly lowered others (EAT 59.24 to 58.83). So the gain is not automatic, and that is worth testing.

**Plan:**
1. Add LoRA (small trainable low-rank layers) to the best idea 2 encoder.
2. Train to classify machine type and attributes from normal clips only.
3. Sub-step: for machines without attributes, make pseudo-labels by clustering embeddings.
4. Sub-step: compare with and without mixup. Keep the same nearest-neighbour back end.

**Decision:** Works if the 5-seed mean beats the frozen encoder by at least 1.5 points on development and at least 4 of 5 seeds win. Then score evaluation once.

**Chart:** UMAP of normal and anomalous clips for two machines, before and after fine-tuning, with the score next to each panel.

**Interview angle:** LoRA, proxy tasks for anomaly detection, and when fine-tuning hurts.

**Sources:** [MERL report, Table 3](https://www.merl.com/publications/docs/TR2026-100.pdf), [WHU report](https://dcase.community/documents/challenge2026/technical_reports/DCASE2026_Huang_45_t2.pdf)

### 5. Can the development score predict the score on new machines? (size: medium, CPU, 3-5 h after ideas 2-4)
**Why:** We will have many configurations. The evaluation machines are different from the development machines. A [2026 paper](https://arxiv.org/abs/2607.04526) reports that on DCASE 2025 the development score did not predict the evaluation score, and proposes a label-free selection rule.

**Plan:**
1. Before looking at evaluation scores, list at least 30 configurations from ideas 2-4 and save their score CSVs.
2. Rank them by: development score; a leave-one-machine-out score; the paper's label-free balance rule.
3. Then score all of them on evaluation, one time.
4. Sub-step: show the source-AUC versus target-AUC trade-off. Sub-step: check decision thresholds (F1) set from training normals only.

**Decision:** A selection rule is useful if its Spearman rank correlation with evaluation score is above 0.5 and higher than the development score's correlation (interval by bootstrap over configuration families). A negative result is also a finding. These configurations are analysis only; they do not replace the frozen scores from ideas 1-4.

**Chart:** Scatter: development score (x) against evaluation score (y), one point per configuration, baseline and published winner as reference lines.

**Interview angle:** Model selection, validation leakage, and distribution shift.

**Sources:** [selection paper](https://arxiv.org/abs/2607.04526), [results page](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring-results)

### 6. Task 7: learn new recording domains without forgetting (size: medium, GPU, 4-6 h)
**Why:** A second, different ML skill, with small data (1.3 GB development). The repo already plans "replay, fine-tuning, frozen encoder". But the official protocol does not give old data for later domains, so replay is only an extra upper reference.

**Plan:**
1. Run the [official baseline](https://github.com/mulimani/dcase2026_task7_baseline) (separate batch-norm layers per domain, picked by lowest entropy). The first-domain checkpoint is provided.
2. Compare: plain fine-tuning; batch-norm-only adaptation; a frozen pretrained encoder with one class centre per domain (no old audio).
3. Sub-step: test other ways to pick the domain at inference. Sub-step: replay with 5-20% of old clips, labelled as outside the protocol.

**Decision:** Works if a protocol-legal method beats the baseline's average of D2 and D3 (52.5% published) by at least 3 points over 5 seeds, winning at least 4 seeds. The metric is class-wise accuracy, averaged per domain.

**Chart:** Accuracy per domain after each learning step, one line per method (the forgetting curve).

**Interview angle:** Catastrophic forgetting and what batch-norm statistics hold.

**Sources:** [task page](https://dcase.community/challenge2026/task-domain-agnostic-incremental-learning-for-audio-classification), [data](https://zenodo.org/records/19335184)

### 7. Task 6: find the moment in a long recording from a text query (size: medium, GPU, 4-6 h)
**Why:** A retrieval and localisation task. Organisers give precomputed CLAP features, so no large audio download is needed (about 1.3 GB, plus 8.8 GB for the synthetic pretraining features).

**Plan:**
1. Run the [official QD-DETR baseline](https://github.com/awkrail/dcase2026_task6_baseline) on CASTELLA, with and without Clotho-Moment pretraining.
2. Compare with a no-training method: cosine similarity over sliding windows, then merge.
3. Sub-step: add a boundary-refinement head. Sub-step: hard negatives from the same recording.

**Decision:** Primary metric R1@0.7 on the CASTELLA test split, 3 seeds. Baseline published values: 10.32 (CASTELLA only) and 13.59 (with pretraining). A change works if it wins by at least 1.5 points in every seed and a bootstrap over recordings is above 0.

**Chart:** Recall against IoU threshold, one line per method.

**Interview angle:** Temporal IoU, recall@k, mAP, two-stage retrieval.

**Sources:** [task page](https://dcase.community/challenge2026/task-audio-moment-retrieval-from-long-audio), [features](https://huggingface.co/datasets/lighthouse-emnlp2024/CASTELLA_CLAP_features)

### 8. Task 5: does the model really listen? (size: medium, GPU, 3-5 h)
**Why:** This task asks questions that should need the audio. The repo's idea of text-only and shuffled-audio controls fits well. The [development set](https://huggingface.co/datasets/Harland/DCASE2026-Task5-DevSet) is about 1 GB and needs no training.

**Plan:**
1. Run one open audio-language model that fits in 40 GB on the development questions.
2. Run three controls on the same questions: no audio, silent audio, audio from another question.
3. Sub-step: break down by question type. Sub-step: shuffle the answer order to detect position bias.

**Decision:** The model uses audio if correct-audio accuracy beats the best control by at least 10 points (paired bootstrap over clips, interval above 0). Published baseline accuracies are 0.46-0.62, random guess 0.25.

**Chart:** Grouped bars: accuracy per question type for each audio condition.

**Interview angle:** Shortcut learning and how to evaluate multimodal models.

**Sources:** [task page](https://dcase.community/challenge2026/task-audio-dependent-question-answering)

## Tried: worked

### Reproduce the official Task 2 baseline and scorer on real data (To-try idea 1), December 2026
**Outcome: reproduced.** The official autoencoder baseline (tag v5.3.0), retrained on the real data and scored with the official evaluator, lands within the 1.5-point rule on both sets and in both modes. Seed mean of 3 seeds, official score in %:

| Set | MSE: ours / published | Mahalanobis: ours / published |
|---|---|---|
| development | 56.65 / 56.66 | 57.54 / 57.66 |
| evaluation | 59.47 / 59.80 | 55.28 / 54.76 |

- **Uncertainty.** Seed ranges: development 55.72 to 57.18 (MSE) and 57.08 to 58.00 (Mahalanobis); evaluation 58.67 to 60.32 (MSE) and 55.10 to 55.54 (Mahalanobis). Only 3 of the planned 5 seeds ran (node CPU overload, then the stop time).
- **Scorer.** `scripts/section_score.py` now follows the official rules (ties get half credit, McClish-standardised pAUC). Largest difference from the official evaluator on every scored CSV: about 4e-14 points.
- **Lesson for the next ideas.** The better mode on development (Mahalanobis) is the worse one on evaluation, and single machines move by several points between seeds. Use several seeds, and do not trust a small development gain.
- Evidence: [results/task2_baseline.json](../results/task2_baseline.json), [chart](figures/task2_baseline.png), [experiment log](experiment-log.md), [findings](findings.md).

## Tried: did not work (and why)

No failed experiments recorded. Include failures and inconclusive comparisons with the evidence and next decision.

## Task 2 formula checks

Three synthetic checks cover 22 clips. The harmonic score goes from 1 to 0 under reversal. A tie with the largest normal score reduced source AUC to 0.95 and pooled partial AUC to 0.75. This validates metric behavior on fixtures. Audio-model evaluation awaits the development split.

Cross-check ties and partial AUC against the organizers’ executable evaluator on released development predictions before comparing detectors.
