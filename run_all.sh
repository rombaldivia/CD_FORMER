#!/usr/bin/env bash
# All runs of the revision. Seeds 42, 28, 128, 2025. Resume-safe: a run whose
# predictions.npz exists is skipped.
#
#   PKL120=ntu120_3danno.pkl PKL60=ntu60_3danno.pkl OUT=runs bash run_all.sh
#
# BLOCK=main   baseline + headreset, NTU120 xsub/xset and NTU60 xsub/xview,
#              16/24/32 frames, 4 seeds
# BLOCK=abl    ablations, 32 frames, X-Sub, seeds 42 and 28, NTU120 and NTU60
#              (DATASETS=NTU60 for NTU60 only)
# BLOCK=all    both
# Other filters: DATASETS, FRAMES, SEEDS, CONFIGS (e.g. CONFIGS="headreset noemb")
set -uo pipefail
PKL120="${PKL120:-ntu120_3danno.pkl}"
PKL60="${PKL60:-ntu60_3danno.pkl}"
OUT="${OUT:-runs}"
BLOCK="${BLOCK:-main}"
mkdir -p "$OUT"

run() {  # dataset protocol frames config seed
  local ds=$1 p=$2 f=$3 cfg=$4 s=$5 pkl
  [[ $ds == NTU120 ]] && pkl=$PKL120 || pkl=$PKL60
  local name="${ds}_${cfg}_${p}_t${f}_s${s}"
  if [[ -f "$OUT/$name/predictions.npz" ]]; then echo "skip $name"; return; fi
  echo "=== $name"
  python -u cdformer_train.py --pkl "$pkl" --dataset "$ds" --protocol "$p" \
    --frames "$f" --config "$cfg" --seed "$s" --out "$OUT" 2>&1 | tee "$OUT/$name.log" \
    || echo "FAILED $name"
}
protos() { [[ $1 == NTU120 ]] && echo "xsub xset" || echo "xsub xview"; }

if [[ $BLOCK == main || $BLOCK == all ]]; then
  for ds in ${DATASETS:-NTU120 NTU60}; do for f in ${FRAMES:-32 24 16}; do
    for cfg in ${CONFIGS:-baseline headreset}; do for p in $(protos "$ds"); do
      for s in ${SEEDS:-42 28 128 2025}; do run "$ds" "$p" "$f" "$cfg" "$s"; done
  done; done; done; done
fi
if [[ $BLOCK == abl || $BLOCK == all ]]; then
  # compared against headreset at the same dataset/frames/seeds (from BLOCK=main)
  for ds in ${DATASETS:-NTU120 NTU60}; do for f in ${FRAMES:-32}; do for s in ${SEEDS:-42 28}; do
    for cfg in ${CONFIGS:-reset_no_freeze no_reset_no_freeze notemb nojemb noemb poolcls poolavg}; do
      run "$ds" xsub "$f" "$cfg" "$s"
  done; done; done; done
fi
