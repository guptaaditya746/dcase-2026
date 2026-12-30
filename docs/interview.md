# Interview prep · DCASE 2026

How to use this page: answer each question out loud in under 90 seconds, then open the model answer. Interviewers ask "why?" next, so practise the reason, not only the fact.

> **Read this first.** **No audio model has been trained yet.** This repo is metric work and study design: a study plan for each of the seven DCASE 2026 tasks, and a **Task 2 scorer** (anomalous machine sounds) checked on **made-up inputs**. None of the numbers is a model result or a leaderboard score. **Known gap:** the scorer counts a tie between a normal and an anomalous clip as a miss, and computes the partial AUC without the standardisation scikit-learn applies.

Words used on this page:
- **Anomaly detection**: the model only hears normal machine sounds in training, and must give a higher "anomaly score" to broken machines later.
- **AUC (area under the ROC curve)**: the chance that a random anomalous clip scores higher than a random normal clip. 1 is perfect, 0.5 is guessing, 0 is perfectly reversed.
- **Partial AUC**: the same idea, but only against the most suspicious normal clips, where false alarms happen.
- **Source / target domain**: source is the usual recording condition with lots of data; target is a new condition (other noise, other settings) with little data.
- **Harmonic mean**: an average that is pulled down hard by the weakest value.

## Whole project in one picture

```mermaid
flowchart LR
    A["Data<br/>made-up scores only,<br/>no audio yet"] --> B["Method<br/>Task 2 scorer:<br/>source AUC, target AUC,<br/>partial AUC, harmonic mean"]
    B --> C["Evaluation<br/>three known cases:<br/>perfect, one tie, reversed"]
    C --> D["Result<br/>1.0 / 0.886 / 0.0<br/>tie: source 0.95,<br/>partial 0.75"]
    D --> E["Gap found<br/>ties counted as misses,<br/>partial AUC not<br/>standardised"]
    E --> F["Lesson<br/>test the metric<br/>before the model"]
```

## 60-second pitch

> DCASE is a yearly challenge on machine listening. For 2026 I focused on Task 2: detecting broken machines from sound, when the recording conditions change. Its score is a harmonic mean of three numbers per machine: AUC on the usual condition, AUC on the new condition, and a partial AUC that looks only at the strictest normal clips. Before trusting any model, I tested the scorer on made-up cases where I know the answer. Perfect ranking gives 1.0, reversed ranking gives 0.0, and a single tie drops the score to 0.886. That test showed a real gap: my scorer counts ties as misses and does not standardise the partial AUC like scikit-learn does. I fixed it until my scorer matched the official evaluator to 4e-14. Then I retrained the official autoencoder baseline on all 12 machines with 3 seeds: 56.65 on development against the published 56.66, and 59.47 on evaluation against 59.80. The lesson: test the metric before the model, then reproduce the baseline before trying to beat it.

## Likely interview questions

1. What does AUC measure, in plain words?
   > *your answer*

   <details><summary>Model answer</summary>

   Take every pair of one anomalous clip and one normal clip. AUC is the share of pairs where the anomaly gets the higher score. So it only cares about the ranking, not the score values. In the tiny demo there are 2 anomalies and 2 normal clips, so 4 pairs; 3 of them are ranked right, which gives 0.75. Because it is threshold-free, it is a good first metric when you do not yet know where you would set the alarm.

   </details>

2. Why does tie handling matter so much for AUC?
   > *your answer*

   <details><summary>Model answer</summary>

   A tie is a pair where the anomaly and the normal clip get the same score. The usual definition, also in scikit-learn, counts it as half right. My scorer counts it as fully wrong (`a > n`). In the tie test this gives a source AUC of 0.95 and a partial AUC of 0.75, lower than the standard values. Ties are common in real detectors when scores are rounded or clipped, so this can change rankings between models. It is a real gap and it is written in the README.

   </details>

3. What is partial AUC, and why does Task 2 use it?
   > *your answer*

   <details><summary>Model answer</summary>

   In a factory, false alarms are expensive: if the alarm rings all day, people ignore it. Partial AUC only compares anomalies against the top 10% most suspicious normal clips, which is the region where you would set a strict alarm. A detector can have a good full AUC but a poor partial AUC if a few normal clips look very anomalous. Here the scorer pools source and target normal clips for this part.

   </details>

4. In the tie case, why did the partial AUC fall more than the full AUC?
   > *your answer*

   <details><summary>Model answer</summary>

   The tie is with the highest-scoring normal clip, which is exactly the clip the partial AUC looks at. The full source AUC has many pairs, so one bad pair costs little: 1.0 drops to 0.95. The partial AUC has only a few pairs, so one bad pair costs a quarter of them: 1.0 drops to 0.75. This is why partial AUC is noisier: it is built from fewer pairs.

   </details>

5. Why a harmonic mean, and not a simple average?
   > *your answer*

   <details><summary>Model answer</summary>

   The harmonic mean is pulled down by the weakest number. In the tie case the three parts are 0.95, 1.0 and 0.75. The simple average would be 0.900; the harmonic mean is 0.886. If any part is 0, the harmonic mean is 0, as in the reversed case. The challenge wants a detector that works in both the old and the new condition, so a model that is great in one and bad in the other should not hide behind an average.

   </details>

6. What is domain shift here, and why separate source and target?
   > *your answer*

   <details><summary>Model answer</summary>

   Domain shift means the test data comes from different conditions than most of the training data: other background noise, other machine settings. In Task 2 the target domain has only a few normal training clips. If you report one AUC over everything, the big source domain can hide a failure on the target domain. So the scorer computes AUC separately with source normals and with target normal clips, both against all anomalies.

   </details>

7. Why test the metric before you have a model?
   > *your answer*

   <details><summary>Model answer</summary>

   If the scorer is wrong, every later comparison is wrong too, and you will not notice, because model scores have no "right answer". With made-up cases you know the answer: perfect ranking must give 1.0, reversed ranking must give 0.0. Those two passed. The tie case is where it went wrong: it gave 0.886 because ties count as misses, which is different from the standard. Finding that before training saved me from reporting numbers that look official but are not.

   </details>

8. You have no trained model. What went wrong, and is that a failure?
   > *your answer*

   <details><summary>Model answer</summary>

   Yes, it is a limit, and I say it first. The time budget for this study ended before training. I chose to spend it on the plan for all seven tasks and on a scorer I can trust, because a model without a trusted metric gives numbers you cannot compare. The plan for the first run is written: pin the official baseline, the split and the evaluator version, reproduce the baseline score, and only then try one change.

   </details>

9. The reversed case gives AUC 0. Is a detector with AUC 0 useless?
   > *your answer*

   <details><summary>Model answer</summary>

   No, it is perfectly informative, just with the wrong sign. Flip the scores and it becomes perfect. It usually means a bug: for example, the model outputs "how normal" (a likelihood) and you used it as "how anomalous". AUC 0.5 is the useless one, because it is guessing. The reversed test is a cheap way to catch a sign error.

   </details>

10. Where could leakage happen in audio anomaly detection?
    > *your answer*

    <details><summary>Model answer</summary>

    The classic case: you cut one long recording into short clips, and some clips land in training and some in validation. The model then recognises the recording, not the machine state. Keep all clips of one recording, or one machine, on the same side. The scorer also refuses duplicate clip keys and a section that is missing a class, and a test checks both.

    </details>

11. How would your scores compare with the official leaderboard today?
    > *your answer*

    <details><summary>Model answer</summary>

    They would not be comparable yet. Two reasons: ties are counted differently, and the official partial AUC uses scikit-learn's standardised version (with `max_fpr=0.1`), which rescales the value. My scorer gives the raw share of correct pairs. So the next step is to run my scorer and the organisers' evaluator on the same released development predictions, make them agree, and then update the test that still expects the old tie values.

    </details>

12. What would you do next, and what would change your mind about the plan?
    > *your answer*

    <details><summary>Model answer</summary>

    First, match the official evaluator. Then pick one task, reproduce the official baseline score on the development split, and only then compare one change against the baseline on the same machines, with an interval. If the baseline cannot be reproduced closely, I would stop and fix the pipeline before trying ideas. If a change helps the source domain but not the target domain, the harmonic mean will show it, and I would not call it a win.

    </details>

## Bugs to find

Bug 1 is a **real gap, documented in the README**. Bugs 2-4 were **planted for practice** in snippets adapted from `scripts/section_score.py` and `src/dcase_2026/baseline.py`; the real code does not have them.

**Bug 1: pairs with equal scores** (real gap, documented in README)

```python
def area(normal, anomaly):
    if not normal or not anomaly:
        raise ValueError("missing class")
    return sum(a > n for a in anomaly for n in normal) / (len(normal) * len(anomaly))
```

Hint: what happens when an anomaly and a normal clip get the same score?

<details><summary>Answer</summary>

A tie counts as a miss. The standard AUC counts it as half right: `sum((a > n) + 0.5 * (a == n) ...)`. This is why the tie case gives a source AUC of 0.95 and a partial AUC of 0.75 here. The partial AUC also needs the standardisation scikit-learn applies before it matches the official score.

</details>

**Bug 2: the strict end**

```python
normal = sorted([x for _, label, x in clips if label == "normal"])
positives = [x for _, label, x in clips if label == "anomaly"]
metrics["partial"] = area(normal[:len(normal) // 10], positives)
```

Hint: which tenth of the normal clips does this keep?

<details><summary>Answer</summary>

`sorted` is ascending, so `normal[:n]` keeps the *lowest*, least suspicious normal clips. The partial AUC then looks easy and comes out too high. The real code sorts with `reverse=True` to keep the highest-scoring normal clips, where false alarms happen.

</details>

**Bug 3: combining the parts**

```python
values = []
for section in sections:
    values.extend([section["source"], section["target"], section["partial"]])
harmonic = len(values) / sum(v for v in values)
```

Hint: try it on the perfect case, where every value is 1.0, and then on the tie case.

<details><summary>Answer</summary>

This is `1 / arithmetic mean`, not the harmonic mean. It gives 1.0 for the perfect case by luck, so a "perfect case only" test would not catch it. The harmonic mean is `len(values) / sum(1 / v for v in values)`, with a guard that returns 0 if any value is 0. Lesson: one known case is not enough to test a metric.

</details>

**Bug 4: the pair share**

```python
anomaly_scores = [0.7, 0.9]
normal_scores = [0.1, 0.8]
pair_accuracy = sum(
    anomaly > normal for anomaly in anomaly_scores for normal in normal_scores
) / len(anomaly_scores)
```

Hint: how many pairs are there?

<details><summary>Answer</summary>

Wrong denominator. There are `len(anomaly_scores) * len(normal_scores)` pairs, not `len(anomaly_scores)`. With the right denominator the demo gives 0.75 (3 of 4 pairs). With the bug the value can go above 1, which an AUC never can.

</details>

## CV bullet points

- Wrote and tested a scorer for the DCASE 2026 Task 2 metric (source AUC, target AUC, partial AUC, harmonic mean per machine section) on made-up fixtures: perfect ranking gives 1.0, reversed ranking 0.0, and one tie 0.886.
- Found and documented, before training any model, that the scorer counts ties as misses (tie case: source AUC 0.95, partial AUC 0.75) and skips scikit-learn's partial-AUC standardisation, so its numbers are not yet comparable with official scores.
- Reproduced the official DCASE 2026 Task 2 autoencoder baseline on all 12 machines (3 seeds, official evaluator): development 56.65 vs published 56.66, evaluation 59.47 vs 59.80 (MSE mode); all four published scores matched within 1.5 points.

## Be ready for these follow-ups

- *"Is this result good?"* There is no model result to judge. What is good is that the scorer was tested on known cases and a real gap was found and written down. What is missing is a trained detector and a check against the official evaluator.
- *"What was your part?"* Say openly that you worked with an AI assistant. Then explain one decision and its reason, for example: "I tested the scorer on perfect, tied and reversed cases first, because model scores have no known right answer and a wrong metric would make every comparison wrong."
- *"Why not just use scikit-learn?"* Fair point, and that is the fix. Writing the metric by hand made me understand it, and the tie test showed exactly where it differs. For real results I would use the organisers' evaluator.
- *"What does Task 2 have to do with domain shift?"* The new recording condition has little data. The harmonic mean over source and target makes sure a detector cannot hide a failure there.

## Where every number comes from

All files are in `results/`. "Tie case" means `section.json -> tie`.

| Number | Meaning | Source |
|---|---|---|
| seven | DCASE 2026 tasks with a study plan | count of task keys in `demo.json -> metrics` |
| 1.0 / 1 | perfect case: every part and the harmonic mean | `section.json -> ordered -> harmonic` and `-> sections[0] -> metrics` |
| 0.0 / 0 | reversed case: every part and the harmonic mean | `section.json -> reversed -> harmonic` and `-> sections[0] -> metrics` |
| 56.65 / 59.47 | baseline, MSE, dev / eval, 3-seed mean | `task2_baseline.json -> decision -> dev_MSE / eval_MSE -> ours_mean` |
| 0.886 | tie case harmonic mean (old strict scorer) | `section.json -> tie -> harmonic` |
| 0.95 | tie case source AUC | `section.json -> tie -> sections[0] -> metrics -> source` |
| 1.0 | tie case target AUC | `section.json -> tie -> sections[0] -> metrics -> target` |
| 0.75 | tie case partial AUC | `section.json -> tie -> sections[0] -> metrics -> partial` |
| a quarter | share of strict-end pairs lost in the tie case | 1 minus `section.json -> tie -> sections[0] -> metrics -> partial` |
| 0.900 | simple average of the three tie-case parts | mean of `section.json -> tie -> sections[0] -> metrics` |
| 0.75 | demo Task 2 pair accuracy | `demo.json -> metrics -> task2_pair_accuracy` |
| 2, 2, 4, 3 of 4 | demo: anomalies, normal clips, pairs, pairs ranked right | inputs in `src/dcase_2026/baseline.py` (`diagnostics`); 3 of 4 = `demo.json -> metrics -> task2_pair_accuracy` |
| 10% / 0.1 | the strict end used by partial AUC | setting in `scripts/section_score.py` (`len(normal)//10`), not a result |
| 0.5 | AUC of random guessing | definition of AUC, not a result |
