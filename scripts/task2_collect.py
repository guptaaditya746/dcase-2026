"""Score the Task 2 baseline runs with the official evaluator and write results/task2_baseline.json.

Steps for every (split, mode, seed):
1. Copy the baseline's score and decision CSVs into the official submission file names
   (anomaly_score_<machine>_section_00_test.csv, decision_result_<machine>_section_00_test.csv),
   in a folder outside the repo.
2. Score them with output_result() from the official evaluator (nttcslab/dcase2026_task2_evaluator).
   Evaluation set: the evaluator's own ground truth. Development set: ground truth built from the
   development file names (they hold "source/target" and "normal/anomaly"), in the evaluator's format.
3. Score the same CSVs with the repo's scripts/section_score.py and record the largest difference.

Usage (paths are arguments so no machine path lands in the repo):
  python scripts/task2_collect.py --ae-dir AE --evaluator EVAL --data-root DATA --work WORK \
      --published PUBLISHED.json --jobs JOBS.jsonl --zips ZIPDIR [--seeds 13711 ...]
"""
import argparse
import csv
import hashlib
import importlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from section_score import evaluate as repo_evaluate  # noqa: E402

DEV = ["ToyCar", "ToyCarEmu", "bearingEmu", "fan", "gearboxEmu", "sliderEmu", "valveEmu"]
EVAL = ["ToyDrone", "ToothBrush", "SewingMachine", "BlowerDustCollector", "Sander"]
TAG = "id(0_)"
ZENODO = {"dev": "https://zenodo.org/records/19336329", "additional_train": "https://zenodo.org/records/20151556",
          "eval_test": "https://zenodo.org/records/20437238"}
MD5 = {  # from the Zenodo API, checked after download
    "dev_fan.zip": "58b79bac4b05bf14a11e9d53e6cdfae9", "dev_ToyCar_r2.zip": "353201db217e25377a7e7eccf9c1c8a7",
    "dev_valveEmu.zip": "f7f74e59773eefa512f24625d88d58f0", "dev_gearboxEmu.zip": "21ef8b6dea66472bc4e7c91a175efdb7",
    "dev_ToyCarEmu.zip": "187b0b3f84d2452d8944d5c831305f15", "dev_sliderEmu.zip": "1cbc87a09883a1aa05a6b2a4308efb83",
    "dev_bearingEmu.zip": "82c2d04c5f48d09842152c34ef273667",
    "eval_data_ToyDrone_train.zip": "af3e4040ef7c67d7ee920608d0c38d82",
    "eval_data_Sander_train.zip": "6cbcfbc65a09c4f3d00b9a55c50502ec",
    "eval_data_SewingMachine_train.zip": "74d08cacba3da88753badd69d19e577b",
    "eval_data_BlowerDustCollector_train.zip": "e79342948772cf51e50ff601cd9621f3",
    "eval_data_ToothBrush_train.zip": "6fa5f81796b5d37b3ed24bb8eff2ea25",
    "eval_data_BlowerDustCollector_test.zip": "ec90d56f189e84e6430fb2878c59cb84",
    "eval_data_ToothBrush_test.zip": "987395506fbb48c570d5d26babcab05e",
    "eval_data_Sander_test.zip": "05f81c9a80e91c7b3cea15f8e8559b44",
    "eval_data_ToyDrone_test.zip": "b36102371c188b630d201d443a00bab2",
    "eval_data_SewingMachine_test.zip": "f0a1a96b48006c301e8cec25e9214046",
}


def git_commit(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dev_ground_truth(data_root, workspace):
    """Development ground truth in the official evaluator's three-file format."""
    for sub in ("ground_truth_data", "ground_truth_domain", "ground_truth_attributes"):
        (workspace / sub).mkdir(parents=True, exist_ok=True)
    for m in DEV:
        names = sorted(p.name for p in (data_root / "dev_data" / "raw" / m / "test").glob("*.wav"))
        rows = lambda f: [[n, f(n)] for n in names]  # noqa: E731
        name = f"ground_truth_{m}_section_00_test.csv"
        for sub, fn in (("ground_truth_data", lambda n: int("_anomaly_" in n)),
                        ("ground_truth_domain", lambda n: int("_target_" in n)),
                        ("ground_truth_attributes", lambda n: n[:-4])):  # identity mapping: names are not hidden
            with open(workspace / sub / name, "w", newline="") as f:
                csv.writer(f, lineterminator="\n").writerows(rows(fn))


def stage(ae_dir, split, mode, seed, out):
    """Copy the baseline CSVs into official submission file names. Returns False if any is missing."""
    out.mkdir(parents=True, exist_ok=True)
    machines = DEV if split == "dev" else EVAL
    suffix = "" if split == "dev" else "_Eval"
    src = Path(ae_dir) / "results" / f"{split}_data" / f"baseline_{mode}"
    for m in machines:
        for kind in ("anomaly_score", "decision_result"):
            f = src / f"{kind}_DCASE2026T2{m}_section_00_test_seed{seed}_{TAG}{suffix}.csv"
            if not f.exists():
                return False
            shutil.copyfile(f, out / f"{kind}_{m}_section_00_test.csv")
    return True


def official(ev, workspace, system_dir, machines):
    cwd = os.getcwd()
    os.chdir(workspace)
    try:
        import io
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            flag, off, _, _, paper = ev.output_result(str(system_dir), machines, ["section_00"],
                                                      result_dir=str(system_dir.parent / "evaluator_out"),
                                                      additional_result_dir=str(system_dir.parent / "evaluator_add"),
                                                      seed=0, tag="", out_all=False)
    finally:
        os.chdir(cwd)
    if flag != 0 or off is None:
        raise RuntimeError(f"official evaluator failed on {system_dir}")
    name = system_dir.name
    res = {"official_score": float(off.loc[name, "official score"]) * 100, "machines": {}}
    for m in machines:
        s = float(paper.loc[(name, "AUC (source)"), m]) * 100
        t = float(paper.loc[(name, "AUC (target)"), m]) * 100
        p = float(paper.loc[(name, "pAUC (source, target)"), m]) * 100
        res["machines"][m] = {"auc_source": s, "auc_target": t, "pauc": p,
                              "machine_score": statistics.harmonic_mean([s, t, p])}
    return res


def repo_check(system_dir, workspace, machines):
    """Largest |repo scorer - official| over all metrics, in percentage points."""
    rows = []
    gt = workspace / "ground_truth_data"
    for m in machines:
        def read(sub):
            with open(workspace / sub / f"ground_truth_{m}_section_00_test.csv") as f:
                return {r[0]: r[1] for r in csv.reader(f)}
        label, domain, attr = read("ground_truth_data"), read("ground_truth_domain"), read("ground_truth_attributes")
        back = {f"{v}.wav": k for k, v in attr.items()}
        with open(system_dir / f"anomaly_score_{m}_section_00_test.csv") as f:
            for name, score in csv.reader(f):
                clip = back.get(name, name)
                rows.append(dict(machine=m, section="00", clip=clip, domain="target" if domain[clip] == "1" else "source",
                                 label="anomaly" if label[clip] == "1" else "normal", score=score))
    del gt
    return repo_evaluate(rows)


def summarise(values):
    return {"mean": statistics.mean(values), "min": min(values), "max": max(values),
            "std": statistics.stdev(values) if len(values) > 1 else None, "n": len(values)}


def main():
    ap = argparse.ArgumentParser()
    for a in ("--ae-dir", "--ae-upstream", "--evaluator", "--data-root", "--work", "--published", "--jobs", "--zips"):
        ap.add_argument(a, type=Path, required=a not in ("--ae-upstream",))
    ap.add_argument("--seeds", type=int, nargs="+", default=[13711, 13712, 13713, 13714, 13715])
    ap.add_argument("--wall-minutes", type=float, default=None, help="start of the first job to end of the last")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "task2_baseline.json")
    args = ap.parse_args()

    ws_eval = args.work / "evaluator_eval"
    ws_dev = args.work / "evaluator_dev"
    for ws in (ws_eval, ws_dev):
        if ws.exists():
            shutil.rmtree(ws)
        shutil.copytree(args.evaluator, ws, ignore=shutil.ignore_patterns(".git", "teams*"))
    for sub in ("ground_truth_data", "ground_truth_domain", "ground_truth_attributes"):
        shutil.rmtree(ws_dev / sub)
    dev_ground_truth(args.data_root, ws_dev)
    sys.path.insert(0, str(ws_eval))
    ev = importlib.import_module("dcase2026_task2_evaluator")

    runs, max_gap, complete = {}, 0.0, {}
    for split, machines, ws in (("dev", DEV, ws_dev), ("eval", EVAL, ws_eval)):
        for mode in ("MSE", "MAHALA"):
            for seed in args.seeds:
                system = args.work / "submission" / split / mode / f"seed{seed}" / f"baseline_{mode}_seed{seed}"
                if not stage(args.ae_dir, split, mode, seed, system):
                    continue
                res = official(ev, ws, system, machines)
                mine = repo_check(system, ws, machines)
                for sec in mine["sections"]:
                    o = res["machines"][sec["machine"]]
                    for k_m, k_o in (("source", "auc_source"), ("target", "auc_target"), ("partial", "pauc")):
                        max_gap = max(max_gap, abs(sec["metrics"][k_m] * 100 - o[k_o]))
                max_gap = max(max_gap, abs(mine["harmonic"] * 100 - res["official_score"]))
                runs.setdefault(split, {}).setdefault(mode, {})[str(seed)] = res
                complete.setdefault(split, {}).setdefault(mode, []).append(seed)

    summary = {}
    for split, modes in runs.items():
        for mode, per_seed in modes.items():
            machines = DEV if split == "dev" else EVAL
            s = {"official_score": summarise([r["official_score"] for r in per_seed.values()]), "machines": {}}
            for m in machines:
                s["machines"][m] = {k: summarise([r["machines"][m][k] for r in per_seed.values()])
                                    for k in ("auc_source", "auc_target", "pauc", "machine_score")}
            summary.setdefault(split, {})[mode] = s

    published = json.loads(args.published.read_text())
    rule = "reproduced if the seed-mean official score is within 1.5 points of the published value"
    decision = {}
    pub_scores = {("dev", "MSE"): 56.66, ("dev", "MAHALA"): 57.66, ("eval", "MSE"): 59.80, ("eval", "MAHALA"): 54.76}
    for (split, mode), pub in pub_scores.items():
        if split in summary and mode in summary[split]:
            ours = summary[split][mode]["official_score"]["mean"]
            decision[f"{split}_{mode}"] = {"ours_mean": ours, "published": pub, "gap": ours - pub,
                                           "reproduced": abs(ours - pub) <= 1.5,
                                           "n_seeds": summary[split][mode]["official_score"]["n"]}

    jobs = [json.loads(line) for line in args.jobs.read_text().splitlines() if line.strip()]
    import numpy
    import sklearn
    import torch
    gpu = None
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
        gpu = {"name": q.split(",")[0].strip(), "memory_total": q.split(",")[1].strip()}
    except Exception:
        pass
    out = {
        "what": "Official DCASE 2026 Task 2 autoencoder baseline, retrained by us, scored with the official evaluator",
        "units": "percent (AUC x 100); official score = harmonic mean of every AUC source, AUC target and pAUC",
        "decision_rule": rule,
        "decision": decision,
        "summary": summary,
        "per_seed": runs,
        "seeds_requested": args.seeds,
        "seeds_complete": complete,
        "published": {
            "dev_official_score": {"MSE": 56.66, "MAHALA": 57.66,
                                   "sources": ["https://www.merl.com/publications/docs/TR2026-100.pdf (Table 5, Total)",
                                               "harmonic mean of the per-machine averages on the task page (56.663 / 57.656)"]},
            "eval_official_score": {"MSE": 59.80289616592438, "MAHALA": 54.76277174340481,
                                    "source": "https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring-results"},
            "dev_per_machine_task_page": {
                "source": "https://dcase.community/challenge2026/task-first-shot-unsupervised-anomalous-sound-detection-for-machine-condition-monitoring",
                "note": "organisers' averages and standard deviations; number of runs not stated",
                "values": published["task_page_dev"]},
            "results_page_per_machine": {
                "note": "results page columns 'AUC' and 'pAUC'. On the development machines 'AUC' equals the mean of the task-page source and target AUC averages; the page does not define it, so this is not confirmed for the evaluation machines",
                "values": {k.rsplit("_", 1)[1]: v["per_machine"] for k, v in published["results_page"].items()}},
        },
        "scorer_check": {"max_abs_gap_repo_vs_official_points": max_gap,
                         "note": "scripts/section_score.py against the official evaluator on every scored CSV"},
        "settings": {"baseline": "nttcslab/dcase2023_task2_baseline_ae tag v5.3.0", "config": "baseline.yaml unchanged "
                     "(128 mels, 5 frames, n_fft 1024, hop 512, batch 256, 100 epochs, Adam lr 0.001, validation 10%)",
                     "input": "near-mic channel only (mono=False -> channel 0, as the official scripts)",
                     "patches": ["batched data loading (__getitems__ + identity collate): same batches, checked equal",
                                 "torch.autograd.set_detect_anomaly off (a debug check; 1-epoch losses identical)",
                                 "matplotlib boxplot keyword renamed labels->tick_labels (plots only)"],
                     "training_device": sorted({j["device"] for j in jobs}),
                     "threads_per_job": 2},
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__,
                     "scikit_learn": sklearn.__version__,
                     "librosa": importlib.import_module("librosa").__version__,
                     "baseline_commit": git_commit(args.ae_upstream) if args.ae_upstream else None,
                     "evaluator_commit": git_commit(args.evaluator)},
        "data": {"zenodo": ZENODO, "toycar_file": "dev_ToyCar_r2.zip (replaces dev_ToyCar.zip; ToyCarEmu is a separate machine)",
                 "md5": {k: {"expected": v, "ok": md5(args.zips / k) == v if (args.zips / k).exists() else None}
                         for k, v in MD5.items()},  # None: zip deleted after a checked run
                 "licence": "CC BY-NC-SA 4.0 (audio not redistributed)"},
        "hardware": {"gpu_on_node": gpu, "note": "training ran on CPU: the GPU was shared with another job and the tiny "
                     "autoencoder was latency-bound there (about 30 s per epoch on GPU against 9 s on 2 CPU threads)"},
        "jobs": {"n": len(jobs), "failed": [j for j in jobs if j["rc"] != 0],
                 "seconds_per_job": summarise([j["seconds"] for j in jobs if j["rc"] == 0]) if jobs else None,
                 "sum_job_seconds": sum(j["seconds"] for j in jobs), "wall_clock_minutes": args.wall_minutes,
                 "parallel_jobs": "4 at first; 2 from about 70 minutes in, when the node was CPU-overloaded"},
    }
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(decision, indent=1), "max gap", max_gap)


if __name__ == "__main__":
    main()
