"""Task 2 score, written to match the official DCASE 2026 Task 2 evaluator. Standard library only.

Input CSV columns: machine,section,clip,domain,label,score (larger score = more anomalous).

Per machine and section the official evaluator (nttcslab/dcase2026_task2_evaluator) computes:
- AUC (source): all anomalies against source-domain normals, with scikit-learn roc_auc_score.
- AUC (target): all anomalies against target-domain normals.
- pAUC: all clips, roc_auc_score(..., max_fpr=0.1). scikit-learn returns the McClish-standardised
  partial AUC, so a random detector gets about 0.5 and a perfect one 1.0.
The official score is the harmonic mean of every AUC (source), AUC (target) and pAUC value,
each first raised to at least the float epsilon (so one zero does not crash the mean).

`evaluate_strict` keeps the repo's first, simpler formula (ties count as misses, pAUC = plain
share of anomalies above the top 10% of normal clips). It is kept only for the teaching chart.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

MAX_FPR = 0.1
EPS = sys.float_info.epsilon


def roc_points(labels, scores):
    """ROC curve points (fpr, tpr), one step per distinct score, like sklearn.metrics.roc_curve."""
    pos = sum(labels)
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        raise ValueError("missing class")
    pairs = sorted(zip(scores, labels), key=lambda p: -p[0])
    fpr, tpr = [0.0], [0.0]
    tp = fp = 0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:  # all tied scores move together
            tp += pairs[j][1]
            fp += 1 - pairs[j][1]
            j += 1
        fpr.append(fp / neg)
        tpr.append(tp / pos)
        i = j
    return fpr, tpr


def trapezoid(x, y):
    return sum((x[k + 1] - x[k]) * (y[k + 1] + y[k]) / 2 for k in range(len(x) - 1))


def roc_auc(labels, scores, max_fpr=None):
    """Same value as sklearn.metrics.roc_auc_score(labels, scores, max_fpr=max_fpr) for binary labels."""
    fpr, tpr = roc_points(labels, scores)
    if max_fpr is None or max_fpr == 1:
        return trapezoid(fpr, tpr)
    stop = next(k for k, f in enumerate(fpr) if f > max_fpr)  # = np.searchsorted(fpr, max_fpr, "right")
    x0, x1, y0, y1 = fpr[stop - 1], fpr[stop], tpr[stop - 1], tpr[stop]
    y_cut = y0 + (y1 - y0) * (max_fpr - x0) / (x1 - x0)
    partial = trapezoid(fpr[:stop] + [max_fpr], tpr[:stop] + [y_cut])
    min_area, max_area = 0.5 * max_fpr ** 2, max_fpr
    return 0.5 * (1 + (partial - min_area) / (max_area - min_area))  # McClish standardisation


def harmonic(values):
    values = [max(v, EPS) for v in values]
    return len(values) / sum(1 / v for v in values)


def _groups(rows):
    groups = defaultdict(list)
    seen = set()
    for r in rows:
        key = (r["machine"], r["section"], r["clip"])
        if key in seen or not all(key):
            raise ValueError("duplicate or empty clip key")
        seen.add(key)
        if r["domain"] not in ("source", "target") or r["label"] not in ("normal", "anomaly"):
            raise ValueError("unknown label or domain")
        score = float(r["score"])
        if not math.isfinite(score):
            raise ValueError("nonfinite prediction")
        groups[key[:2]].append((r["domain"], r["label"], score))
    if not groups:
        raise ValueError("empty input")
    return groups


def evaluate(rows):
    """Official-style metrics per (machine, section) and the official score (harmonic mean)."""
    result, values = [], []
    for (machine, section), clips in sorted(_groups(rows).items()):
        metrics = {}
        for domain in ("source", "target"):
            kept = [(label == "anomaly", x) for d, label, x in clips if label == "anomaly" or d == domain]
            metrics[domain] = roc_auc([int(a) for a, _ in kept], [x for _, x in kept])
        metrics["partial"] = roc_auc([int(label == "anomaly") for _, label, _ in clips],
                                     [x for _, _, x in clips], max_fpr=MAX_FPR)
        values.extend(metrics.values())
        result.append(dict(machine=machine, section=section, metrics=metrics))
    return dict(sections=result, harmonic=harmonic(values))


def _strict_area(normal, anomaly):
    if not normal or not anomaly:
        raise ValueError("missing class")
    return sum(a > n for a in anomaly for n in normal) / (len(normal) * len(anomaly))


def evaluate_strict(rows):
    """The repo's first formula (not official): ties are misses, pAUC is not standardised."""
    result, values = [], []
    for (machine, section), clips in sorted(_groups(rows).items()):
        positives = [x for _, label, x in clips if label == "anomaly"]
        normal = sorted([x for _, label, x in clips if label == "normal"], reverse=True)
        metrics = {}
        for domain in ("source", "target"):
            controls = [x for d, label, x in clips if label == "normal" and d == domain]
            metrics[domain] = _strict_area(controls, positives)
        metrics["partial"] = _strict_area(normal[:len(normal) // 10], positives)
        values.extend(metrics.values())
        result.append(dict(machine=machine, section=section, metrics=metrics))
    return dict(sections=result, harmonic=0. if 0 in values else len(values) / sum(1 / v for v in values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    with parser.parse_args().csv.open(newline="") as f:
        print(json.dumps(evaluate(csv.DictReader(f)), indent=2))
