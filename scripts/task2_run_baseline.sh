#!/bin/bash
# Run the official DCASE 2026 Task 2 autoencoder baseline: train once per (machine, seed),
# then score the test clips twice (MSE mode and Mahalanobis mode). One job = one (machine, seed).
#
# Usage: AE_DIR=<patched baseline checkout> OUT=<work dir> bash scripts/task2_run_baseline.sh SEED [SEED ...]
#   AE_DIR  copy of nttcslab/dcase2023_task2_baseline_ae (tag v5.3.0) with data/dcase2026t2 -> the unzipped data,
#           plus the two speed patches described in docs/experiment-log.md (same numbers, faster).
#   OUT     where per-job logs and timing lines go (never inside the repo).
#   EXTRA   extra train.py flags for smoke tests only (e.g. --epochs=1). DEV/EVAL override the machine lists.
#   WORKERS parallel jobs (default 4), THREADS CPU threads per job (default 2), DEVICE cpu|cuda (default cpu).
# Jobs run seed by seed, so a cut-short run still has complete seeds.
set -euo pipefail
: "${AE_DIR:?set AE_DIR}" "${OUT:?set OUT}"
WORKERS=${WORKERS:-4}; THREADS=${THREADS:-2}; DEVICE=${DEVICE:-cpu}; PY=${PY:-python}
DEV=${DEV-"ToyCar ToyCarEmu bearingEmu fan gearboxEmu sliderEmu valveEmu"}
EVAL=${EVAL-"ToyDrone ToothBrush SewingMachine BlowerDustCollector Sander"}
EXTRA=${EXTRA:-}
mkdir -p "$OUT/logs"

job() {  # $1 seed, $2 machine, $3 -d|-e
  local seed=$1 m=$2 mode=$3 log="$OUT/logs/${2}_seed${1}.log" t0 rc=0
  cd "$AE_DIR"
  export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS NUMBA_NUM_THREADS=$THREADS
  export AE_DETECT_ANOMALY=0
  local cuda=False; [ "$DEVICE" = cuda ] && cuda=True
  local common=(--dataset="DCASE2026T2$m" "$mode" -tag="id(0_)" --use_ids 0 --mono=False --seed="$seed"
                --use_cuda="$cuda" --result_directory=results --export_dir=baseline $EXTRA)
  t0=$(date +%s)
  {
    timeout 5400 "$PY" train.py "${common[@]}" --train_only &&
    timeout 900 "$PY" train.py "${common[@]}" --score MSE --test_only &&
    timeout 900 "$PY" train.py "${common[@]}" --score MAHALA --test_only
  } > "$log" 2>&1 || rc=$?
  echo "{\"machine\": \"$m\", \"seed\": $seed, \"mode\": \"$mode\", \"device\": \"$DEVICE\", \"rc\": $rc, \"seconds\": $(( $(date +%s) - t0 ))}" >> "$OUT/jobs.jsonl"
}
export -f job
export AE_DIR OUT THREADS DEVICE PY EXTRA

for seed in "$@"; do
  for m in $DEV; do echo "$seed $m -d"; done
  for m in $EVAL; do echo "$seed $m -e"; done
done | xargs -P "$WORKERS" -L 1 bash -c 'job "$0" "$1" "$2"'
