# Findings

## Task 2 formula checks

Three synthetic checks cover 22 clips. The harmonic score goes from 1 to 0 under reversal. A tie with the largest normal score reduced source AUC to 0.95 and pooled partial AUC to 0.75. This validates metric behavior on fixtures. Audio-model evaluation awaits the development split.

## Task 2: the official baseline, retrained on the real data

**In one sentence.** We retrained the organisers' autoencoder on the real DCASE 2026 Task 2 data, scored it with the organisers' own evaluator, and landed within 1.5 points of every published score, so the pipeline and the scorer can be trusted for the next ideas.

```mermaid
flowchart LR
    A[Zenodo zips<br/>MD5 checked] --> B[Log-mel features<br/>near mic, 128 x 5 frames]
    B --> C[Autoencoder<br/>trained on normal clips only<br/>one per machine and seed]
    C --> D1[MSE mode<br/>reconstruction error]
    C --> D2[Mahalanobis mode<br/>error scaled by covariance]
    D1 --> E[Submission CSVs<br/>score + decision per clip]
    D2 --> E
    E --> F[Official evaluator<br/>AUC source, AUC target, pAUC]
    F --> G[Official score<br/>harmonic mean]
    E --> H[Repo scorer<br/>same numbers, checked]
```

![Task 2 baseline per machine](figures/task2_baseline.png)

**Headline** (all numbers in % from `results/task2_baseline.json -> decision` and `-> summary`):

| Set | Mode | Seeds | Our official score, seed mean | Lowest to highest seed | Published | Gap | Within 1.5? |
|---|---|---|---|---|---|---|---|
| development | MSE | 3 | 56.65 | 55.72 to 57.18 | 56.66 | -0.01 | yes |
| development | Mahalanobis | 3 | 57.54 | 57.08 to 58.00 | 57.66 | -0.12 | yes |
| evaluation | MSE | 3 | 59.47 | 58.67 to 60.32 | 59.80 | -0.33 | yes |
| evaluation | Mahalanobis | 3 | 55.28 | 55.10 to 55.54 | 54.76 | +0.52 | yes |

**What this shows, in plain words.**
- The baseline is reproduced on both sets and in both modes (decision rule: seed mean within 1.5 points of the published score).
- It is a weak detector. Official scores sit in the mid-50s, where 50 is random guessing.
- **Seed matters a lot for single machines.** See the seed ranges in the chart. So a single run of a new idea can look better or worse by chance; later ideas need several seeds.
- **Domain shift is the main weakness.** On many machines the target-domain AUC (only 10 training clips came from the target domain) is far below the source-domain AUC, and sometimes below 50.
- **Neither mode wins everywhere.** Mahalanobis is better on the development set, MSE is better on the evaluation set. Choosing the mode on the development set would have picked the worse mode for the evaluation set. This is idea 5's question (does the development score predict new machines?) in a small form.

**Honest limits.**
- We ran 3 seeds (13711, 13712, 13713), not the 5 we planned. The node became CPU-overloaded, so parallel jobs were cut from 4 to 2, and seeds 13714 and 13715 did not fit before the stop time. With 3 seeds the seed range is a rough guide, not a confidence interval.
- Training ran on CPU, not GPU (see the experiment log). Same algorithm, but floating-point rounding differs, so single numbers will not match a GPU run exactly.
- The published development numbers are averages over an unknown number of organiser runs; their per-machine standard deviations reach several points.
- The results page's per-machine "AUC" column for the evaluation set is not defined on the page. We compare only official scores and pAUC there.
- `results/section.json` and `docs/figures/section.png` still show the repo's first (strict) formula on made-up data. They are teaching material, not official scores.
