"""Task 2 formula check. Input CSV columns: machine,section,clip,domain,label,score."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def area(normal, anomaly):
    if not normal or not anomaly:
        raise ValueError("missing class")
    return sum(a > n for a in anomaly for n in normal) / (len(normal)*len(anomaly))


def evaluate(rows):
    groups = defaultdict(list)
    seen = set()
    for r in rows:
        key = (r["machine"],r["section"],r["clip"])
        if key in seen or not all(key):
            raise ValueError("duplicate or empty clip key")
        seen.add(key)
        if r["domain"] not in ("source","target") or r["label"] not in ("normal","anomaly"):
            raise ValueError("unknown label or domain")
        score = float(r["score"])
        if not math.isfinite(score):
            raise ValueError("nonfinite prediction")
        groups[key[:2]].append((r["domain"],r["label"],score))
    if not groups:
        raise ValueError("empty input")
    result = []
    values = []
    for (machine,section), clips in sorted(groups.items()):
        positives = [x for _,label,x in clips if label=="anomaly"]
        normal = sorted([x for _,label,x in clips if label=="normal"], reverse=True)
        metrics = {}
        for domain in ("source","target"):
            controls = [x for d,label,x in clips if label=="normal" and d==domain]
            metrics[domain] = area(controls, positives)
        metrics["partial"] = area(normal[:len(normal)//10], positives)
        values.extend(metrics.values())
        result.append(dict(machine=machine, section=section, metrics=metrics))
    return dict(sections=result, harmonic=0. if 0 in values else len(values)/sum(1/v for v in values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    with parser.parse_args().csv.open(newline="") as f:
        print(json.dumps(evaluate(csv.DictReader(f)), indent=2))
