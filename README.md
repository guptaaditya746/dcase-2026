# DCASE 2026

**Interview prep:** [60-second pitch, questions, bugs to find and CV bullets](docs/interview.md)

[Research guide](research/README.md) · [Paper draft](research/manuscript.md) · [Remote runs](research/REMOTE.md)

**Question.** Which audio models still work when the recording conditions, labels or tasks change?

**Answer so far.** **The official Task 2 baseline is reproduced on the real data.** We retrained the organisers' autoencoder on all 12 machines with 3 seeds and scored it with the official evaluator. All four scores land within 1.5 points of the published ones:

| Set | Mode | Ours (3-seed mean, range) | Published |
|---|---|---|---|
| Development | MSE | 56.65 (55.72–57.18) | 56.66 |
| Development | Mahalanobis | 57.54 (57.08–58.00) | 57.66 |
| Evaluation | MSE | 59.47 (58.67–60.32) | 59.80 |
| Evaluation | Mahalanobis | 55.28 (55.10–55.54) | 54.76 |

[Numbers](results/task2_baseline.json) · [Chart](docs/figures/task2_baseline.png) · [Findings](docs/findings.md). 3 seeds, not the planned 5 (time). Our scorer now follows the official rules (ties count half, standardised partial AUC) and matches the official evaluator to 4e-14 points.

![Our baseline against the published one](docs/figures/task2_baseline.png)

**Earlier work:** a study plan for each of the seven tasks, and a Task 2 scorer checked on 22 made-up clips:

![What the Task 2 score rewards, on three made-up cases](docs/figures/section.png)

> **Read this first.** The section below uses made-up inputs and the old strict scorer (`evaluate_strict`). **Fixed gap:** that scorer counted a tie between a normal and an anomalous clip as a miss, and computes the partial AUC without the standardisation scikit-learn applies. On the tie case, scikit-learn's `roc_auc_score` gives 0.975 for the source AUC (here 0.95) and 0.934 for the partial AUC with `max_fpr=0.1` (here 0.75). `section_score.py` now matches the organisers' evaluator; the real-data numbers above use it.

## The seven tasks

| Task | Study | Official source |
| --- | --- | --- |
| 1 | [Heterogeneous audio classification](tasks/task1/README.md) | [Protocol](https://dcase.community/challenge2026/task-heterogeneous-audio-classification) |
| 2 | [Noise-aware anomalous sound detection](tasks/task2/README.md) | [Protocol](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring) |
| 3 | [Semantic acoustic imaging](tasks/task3/README.md) | [Protocol](https://dcase.community/challenge2026/task-semantic-acoustic-imaging-for-sound-event-localization-and-detection-from-spatial-audio-and-audiovisual-scenes) |
| 4 | [Spatial semantic segmentation](tasks/task4/README.md) | [Protocol](https://dcase.community/challenge2026/task-spatial-semantic-segmentation-of-sound-scenes) |
| 5 | [Audio-dependent question answering](tasks/task5/README.md) | [Protocol](https://dcase.community/challenge2026/task-audio-dependent-question-answering) |
| 6 | [Audio moment retrieval](tasks/task6/README.md) | [Protocol](https://dcase.community/challenge2026/task-audio-moment-retrieval-from-long-audio) |
| 7 | [Domain-agnostic incremental audio classification](tasks/task7/README.md) | [Protocol](https://dcase.community/challenge2026/task-domain-agnostic-incremental-learning-for-audio-classification) |

## How the Task 2 score works

```mermaid
flowchart LR
    A["Detector gives every clip<br/>an anomaly score"] --> B["Per machine section"]
    B --> C["AUC: source-domain normals<br/>vs all anomalies"]
    B --> D["AUC: target-domain normals<br/>vs all anomalies"]
    B --> E["Partial AUC: top 10%<br/>of normal scores"]
    C & D & E --> F["Harmonic mean<br/>(any zero gives zero)"]
```

The harmonic mean punishes a detector that is good in one domain and bad in the other, which is the point of the task: machines recorded in new conditions.

## Results on the made-up checks

| Case | AUC source | AUC target | Partial AUC | Harmonic mean |
|---|--:|--:|--:|--:|
| All anomalies score highest | 1.00 | 1.00 | 1.00 | 1.00 |
| One anomaly ties the top normal clip | 0.95 | 1.00 | 0.75 | 0.89 |
| Scores flipped | 0.00 | 0.00 | 0.00 | 0.00 |

[Raw numbers](results/section.json) · [Scorer](scripts/section_score.py) · [Tests](scripts/test_section.py)

## What this teaches

- **AUC is a ranking metric.** It only asks whether anomalies score above normal clips, so how ties are counted matters.
- **Partial AUC looks at the strict end.** It only uses the most suspicious normal clips, where false alarms are expensive.
- **Test the metric before the model.** Known cases (perfect, tie, reversed) show exactly what a scorer does. Here the tie test still expects the tie-as-miss values, so update it when the scorer is matched to the official one.

## Open work

- Compare this scorer with the organisers' evaluator on released development predictions, ties included, then update `scripts/test_section.py`.
- Pick one task, pin its baseline, sample rate, split and evaluator version, and train a first model ([run plan](docs/PLAN.md)).

## Try it

```bash
python -m unittest discover -s tests -v   # standard library only
python scripts/demo.py                    # tiny made-up example, prints JSON
python scripts/test_section.py            # scorer checks (not part of CI)
```

Redraw the new chart from the saved results (needs matplotlib): `python scripts/plot_section.py`

[Run plan](docs/PLAN.md) · [Ideas log](docs/ideas-log.md) · [Experiment log](docs/experiment-log.md) · [Findings](docs/findings.md) · [Next steps](docs/next-steps.md) · [Learning notes](NOTES.md) · [Cluster guide](docs/slurm-guide.md)

[DCASE 2026](https://dcase.community/challenge2026/) · [Sources](NOTICE.md)
