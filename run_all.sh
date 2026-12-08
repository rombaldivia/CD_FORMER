#!/usr/bin/env bash
# Every baseline and head-reset run of the revision, seeds 42, 28, 128, 2025.
# Resume-safe: a run whose predictions.npz exists is skipped.
#   PKL120=ntu120_3danno.pkl PKL60=ntu60_3danno.pkl OUT=runs bash run_all.sh
# Subset with env vars, e.g.  CONFIGS="headreset" FRAMES="32" DATASETS="NTU120" bash run_all.sh
set -uo pipefail
PKL120="${PKL120:-ntu120_3danno.pkl}"
PKL60="${PKL60:-ntu60_3danno.pkl}"
OUT="${OUT:-runs}"
SEEDS="${SEEDS:-42 28 128 2025}"
CONFIGS="${CONFIGS:-baseline headreset}"
FRAMES="${FRAMES:-32 24 16}"
DATASETS="${DATASETS:-NTU120 NTU60}"
mkdir -p "$OUT"
for ds in $DATASETS; do
  if [[ $ds == NTU120 ]]; then pkl=$PKL120; protos="xsub xset"; else pkl=$PKL60; protos="xsub xview"; fi
  for f in $FRAMES; do for cfg in $CONFIGS; do for p in $protos; do for s in $SEEDS; do
    name="${ds}_${cfg}_${p}_t${f}_s${s}"
    if [[ -f "$OUT/$name/predictions.npz" ]]; then echo "skip $name"; continue; fi
    echo "=== $name"
    python -u cdformer_train.py --pkl "$pkl" --dataset "$ds" --protocol "$p" \
      --frames "$f" --config "$cfg" --seed "$s" --out "$OUT" 2>&1 | tee "$OUT/$name.log" \
      || echo "FAILED $name"
  done; done; done; done
done
