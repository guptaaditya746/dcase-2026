# Results

| File | What it holds |
|---|---|
| [task2_baseline.json](task2_baseline.json) | **Real result.** The official Task 2 autoencoder baseline, retrained by us on the real DCASE 2026 data (3 seeds, MSE and Mahalanobis modes) and scored with the official evaluator. Per machine: AUC source, AUC target, pAUC; official scores per seed and seed mean; published values with source links; versions, commits, data MD5 sums, run times. Chart: [task2_baseline.png](../docs/figures/task2_baseline.png) from `scripts/plot_task2.py`. |
| [section.json](section.json) | Task 2 scorer on three made-up cases (perfect, tie, reversed), made with the repo's **first, strict** formula (ties count as misses, plain partial AUC). The scorer now follows the official rules; `evaluate_strict` in `scripts/section_score.py` still gives these numbers. Not a model result. |
| [demo.json](demo.json) | Output of the tiny made-up CPU demo. CI checks it still matches. |

`task2_baseline.json` holds after-the-challenge scores computed with the official evaluator; it is not a challenge submission. The other files are not model results. The main [README](../README.md) explains each result and its limits.

## Run record

Save one Markdown report per run with its date, commit, configuration, seed, data revision, split, evaluator, hardware, elapsed time, reference score, candidate score, uncertainty and conclusion. Keep raw outputs in `runs/`.
