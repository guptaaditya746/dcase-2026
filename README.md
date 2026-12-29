# DCASE 2026

[Research guide](research/README.md) · [Paper draft](research/manuscript.md) · [Remote runs](research/REMOTE.md)

**Which audio models still work when recording conditions, labels or tasks change?**

This retrospective covers all seven tasks. Each task has its own data, protocol and score. The CPU demo calculates one local diagnostic per task on invented examples.

**Status** · CPU demonstration with synthetic inputs. Official evaluation pending.

## Tasks

| Task | Study | Official source |
| --- | --- | --- |
| 1 | [Heterogeneous audio classification](tasks/task1/README.md) | [Protocol](https://dcase.community/challenge2026/task-heterogeneous-audio-classification) |
| 2 | [Noise-aware anomalous sound detection](tasks/task2/README.md) | [Protocol](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring) |
| 3 | [Semantic acoustic imaging](tasks/task3/README.md) | [Protocol](https://dcase.community/challenge2026/task-semantic-acoustic-imaging-for-sound-event-localization-and-detection-from-spatial-audio-and-audiovisual-scenes) |
| 4 | [Spatial semantic segmentation](tasks/task4/README.md) | [Protocol](https://dcase.community/challenge2026/task-spatial-semantic-segmentation-of-sound-scenes) |
| 5 | [Audio-dependent question answering](tasks/task5/README.md) | [Protocol](https://dcase.community/challenge2026/task-audio-dependent-question-answering) |
| 6 | [Audio moment retrieval](tasks/task6/README.md) | [Protocol](https://dcase.community/challenge2026/task-audio-moment-retrieval-from-long-audio) |
| 7 | [Domain-agnostic incremental audio classification](tasks/task7/README.md) | [Protocol](https://dcase.community/challenge2026/task-domain-agnostic-incremental-learning-for-audio-classification) |

## Quick start

Use Python 3.11 or newer from the repository root. The demo and tests use the standard library.

```bash
python scripts/demo.py
python -m unittest discover -s tests -v
```

The demo prints JSON. The [saved example](results/demo.json) is reproducible without a GPU or a dataset download.

## First experiment

Choose one task from the table. Follow its official development-data terms and record the baseline revision, sample rate, split manifest and evaluator version.

[Run plan](docs/PLAN.md) · [Ideas log](docs/ideas-log.md) · [Learning notes](NOTES.md) · [Results](results/README.md)

[DCASE 2026 archive](https://dcase.community/challenge2026/)

## Task 2 formula checks

Three synthetic checks cover 22 clips. The harmonic score goes from 1 to 0 under reversal. A tie with the largest normal score reduced source AUC to 0.95 and pooled partial AUC to 0.75. This validates metric behavior on fixtures. Audio-model evaluation awaits the development split. [Measurements](results/section.json) · [Run instructions](docs/experiment-log.md) · [Cluster guide](docs/slurm-guide.md)
