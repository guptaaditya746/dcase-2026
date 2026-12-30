# Experiment Log

## Task 2 formula checks

Three synthetic checks cover 22 clips. The harmonic score goes from 1 to 0 under reversal. A tie with the largest normal score reduced source AUC to 0.95 and pooled partial AUC to 0.75. This validates metric behavior on fixtures. Audio-model evaluation awaits the development split.

Run `python scripts/test_section.py`. For real outputs use `python scripts/section_score.py scores.csv` with a header machine,section,clip,domain,label,score. Use source or target, normal or anomaly, and larger scores for anomalies. The [Task 2 equations](https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring) pool anomalies across domains. Compare against domain-specific normals and the highest scoring tenth of pooled normals. Ties lose under the strict indicator. Combine all components by harmonic mean. The fixture uses integers 0 through 19 alternating target and source, then anomalies 20 and 21. Change 21 to 19 for the tie. Reverse all original scores for the failure case.

## Allocation closeout

The research step closed when the five-hour Codex allowance reached the reserved 5%. Slurm still had time available. One existing allocation served all eight studies. The work stopped before additional training.

## Task 2: official autoencoder baseline on the real data (December 2026)

**Goal.** Reproduce the organisers' autoencoder baseline for Task 2 on the real DCASE 2026 data and score it with the organisers' own evaluator. This is To-try idea 1 in [ideas-log.md](ideas-log.md).

**Decision rule, fixed before running.** Reproduced if the seed-mean official score is within 1.5 points of the published value. Nothing was chosen on the evaluation set: the baseline's settings were used unchanged.

**Data** (licence CC BY-NC-SA 4.0, not in this repo). From Zenodo: [development](https://zenodo.org/records/19336329) (7 machines), [additional training](https://zenodo.org/records/20151556) and [evaluation](https://zenodo.org/records/20437238) (5 machines). All 17 zip files matched the MD5 sums that the Zenodo API lists (`results/task2_baseline.json -> data -> md5`). For ToyCar we used `dev_ToyCar_r2.zip`: the Zenodo page says it replaces the old ToyCar file. `dev_ToyCarEmu.zip` is a different machine (an emulated one) and is also part of the task. Each machine has 1000 training clips (990 source, 10 target) and 200 test clips.

**Code.**
- Baseline: [nttcslab/dcase2023_task2_baseline_ae](https://github.com/nttcslab/dcase2023_task2_baseline_ae), tag `v5.3.0` (commit `f44242e`), the version whose README covers DCASE 2026. `baseline.yaml` unchanged: 128 mel bands, 5 frames, 100 epochs, batch 256, Adam with learning rate 0.001. Input: the near microphone only (channel 0), as in the official scripts. One model per machine and seed; both scoring modes (MSE and Mahalanobis) use the same trained model, as in the official scripts.
- Evaluator: [nttcslab/dcase2026_task2_evaluator](https://github.com/nttcslab/dcase2026_task2_evaluator), commit `f6a94a2`. It is the scorer of record. It has ground truth for the evaluation set only. For the development set we built ground truth files in the same format from the file names (they contain source/target and normal/anomaly).

**Three small patches to the baseline** (none changes a number):
1. Data loading returns a whole batch at once instead of one sample at a time. Checked: every batch is equal (values, types and order) to the original loader's batch.
2. `torch.autograd.set_detect_anomaly(True)` turned off. It is a debugging check and made each training step about 60 times slower in a quick timing check. Checked: the losses of a 1-epoch run are identical to the unpatched code.
3. A plotting keyword renamed for the newer matplotlib (`labels` -> `tick_labels`). Plots only.

**Where it ran.** On CPU, 2 threads per job. The GPU was shared with another training job, and this tiny network was limited by waiting time on the GPU: about 30 s per epoch on the GPU against about 9 s on 2 CPU threads. At first 4 jobs ran side by side; when the node became overloaded we dropped to 2.

**Commands** (paths are placeholders):
```bash
AE_DIR=<patched baseline> OUT=<work dir> WORKERS=4 THREADS=2 \
  bash scripts/task2_run_baseline.sh 13711 13712 13713 13714 13715
python scripts/task2_collect.py --ae-dir <patched baseline> --ae-upstream <baseline clone> \
  --evaluator <evaluator clone> --data-root <data>/dcase2026t2 --work <scoring dir> \
  --published <parsed published numbers> --jobs <work dir>/jobs.jsonl --zips <zip dir>
python scripts/plot_task2.py
```

**Repo scorer.** `scripts/section_score.py` used to count a tie as a miss and used a plain, unstandardised partial AUC. The official evaluator uses scikit-learn's `roc_auc_score`: a tie gets half credit, and `max_fpr=0.1` returns the McClish-standardised partial AUC. We rewrote the repo scorer to follow the same rules with the standard library only. On every CSV we scored, the largest difference from the official evaluator was `results/task2_baseline.json -> scorer_check` (floating-point rounding only). `tests/test_task2_scorer.py` checks hand-worked cases in CI and compares with scikit-learn where it is installed. The old formula stays as `evaluate_strict`, only for the teaching chart `docs/figures/section.png`; `results/section.json` was made with that old formula.

**What ran.** 3 seeds (13711, 13712, 13713) x 12 machines = 36 trainings, each scored in both modes. All 36 jobs finished without error (`results/task2_baseline.json -> jobs`). One job took 631 to 2232 s (mean 1231 s); wall clock 302.4 minutes; 44320 job-seconds in total. Planned 5 seeds; seeds 13714 and 13715 were cut: the node became CPU-overloaded, parallel jobs were lowered from 4 to 2, and the hard stop time came first.

**Result** (official score in %, from `results/task2_baseline.json -> decision`):

| Set | Mode | Seeds | Our official score, seed mean | Lowest to highest seed | Published | Gap | Within 1.5? |
|---|---|---|---|---|---|---|---|
| development | MSE | 3 | 56.65 | 55.72 to 57.18 | 56.66 | -0.01 | yes |
| development | Mahalanobis | 3 | 57.54 | 57.08 to 58.00 | 57.66 | -0.12 | yes |
| evaluation | MSE | 3 | 59.47 | 58.67 to 60.32 | 59.80 | -0.33 | yes |
| evaluation | Mahalanobis | 3 | 55.28 | 55.10 to 55.54 | 54.76 | +0.52 | yes |

All four are within the 1.5-point rule, so the baseline is **reproduced**. Per-machine numbers are in the JSON and in [the chart](figures/task2_baseline.png).

**Failures and fixes on the way.**
- The first smoke run failed: the batched loader was also used by the test loader, which still collated sample by sample. Fixed by giving the test loader the same identity collate (batches checked equal).
- The first fan smoke run failed at the end of testing: the newer matplotlib no longer accepts `boxplot(labels=...)` (patch 3).
- In our first smoke test (a timing check, not saved in results) the unmodified code took about 48 s per epoch, with 100 epochs per model and 60 models planned. A profile showed the debug check was most of it. That is why patch 2 exists.

## 30 Dec 2026: cleanup

- Removed the 17 downloaded Task 2 zip archives (8157285315 bytes, outside the repo). They were already unpacked, and their MD5 sums are recorded in `results/task2_baseline.json`. To get them again, download the same files from the Zenodo records listed in `results/task2_baseline.json` and check the MD5 sums.
