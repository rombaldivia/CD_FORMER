#!/usr/bin/env bash
# Launch the revision's training queue, N runs at a time, one per GPU.
#
# Works on any machine: Kaggle (2x T4), Colab (1 GPU), or a local box.
# It is RESUME-SAFE: a run whose results.json already exists is skipped, so
# when a Kaggle session is cut off at the time limit you just start it again
# and it picks up where it stopped.
#
#   PKL120=/kaggle/input/ntu120/ntu120_3danno.pkl \
#   PKL60=/kaggle/input/ntu60/ntu60_3danno.pkl \
#   OUTPUT_ROOT=/kaggle/working/cdformer_runs \
#   bash run_queue.sh
#
# Pick a subset with BLOCK:
# Seeds: 42, 28, 128, 2025.
#   BLOCK=main32   NTU120 32 frames, 4 seeds, X-Sub + X-Set        (8 runs)
#   BLOCK=support  NTU120 16 and 24 frames, 4 seeds, both protocols (16 runs)
#   BLOCK=ntu60    NTU60 16/24/32 frames, 4 seeds, X-Sub + X-View   (24 runs)
#   BLOCK=abl      ablations, NTU120 X-Sub 32f, seeds 42 and 28     (14 runs)
#   BLOCK=all      everything, in priority order                   (62 runs)

set -euo pipefail

PKL120="${PKL120:-/kaggle/input/ntu120/ntu120_3danno.pkl}"
PKL60="${PKL60:-/kaggle/input/ntu60/ntu60_3danno.pkl}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/kaggle/working/cdformer_runs}"
SCRIPT="${SCRIPT:-train_cdformer_heldout.py}"
MICRO_BATCH="${MICRO_BATCH:-20}"
ACCUMULATION_STEPS="${ACCUMULATION_STEPS:-20}"
WORKERS="${WORKERS:-2}"
BLOCK="${BLOCK:-all}"

# Scoring the official partition every epoch quantifies how much test-set
# checkpoint selection WOULD have inflated the result -- a number worth having
# in the response letter.  It also costs roughly 15-25% more time per epoch,
# so run it on one run, not on all of them.
#   TRACK_BIAS=all     every run
#   TRACK_BIAS=first   only the first run of the queue  (default)
#   TRACK_BIAS=none    never
TRACK_BIAS="${TRACK_BIAS:-first}"

# How many runs to keep in flight.  One per GPU.
if [[ -n "${PARALLEL:-}" ]]; then
  N_GPU="$PARALLEL"
elif command -v nvidia-smi >/dev/null 2>&1; then
  N_GPU=$(nvidia-smi --list-gpus | wc -l)
else
  N_GPU=1
fi

# ---------------------------------------------------------------- the queue
# Seeds used by the team: 42, 28, 128, 2025 (seed 42 first everywhere).
# Each entry: name|dataset|protocol|frames|seed|extra-flags
MAIN32=(
  "xsub_t32_s42|ntu120|xsub|32|42|"
  "xset_t32_s42|ntu120|xset|32|42|"
  "xsub_t32_s28|ntu120|xsub|32|28|"
  "xset_t32_s28|ntu120|xset|32|28|"
  "xsub_t32_s128|ntu120|xsub|32|128|"
  "xset_t32_s128|ntu120|xset|32|128|"
  "xsub_t32_s2025|ntu120|xsub|32|2025|"
  "xset_t32_s2025|ntu120|xset|32|2025|"
)
SUPPORT=(
  "xsub_t24_s42|ntu120|xsub|24|42|"
  "xset_t24_s42|ntu120|xset|24|42|"
  "xsub_t24_s28|ntu120|xsub|24|28|"
  "xset_t24_s28|ntu120|xset|24|28|"
  "xsub_t24_s128|ntu120|xsub|24|128|"
  "xset_t24_s128|ntu120|xset|24|128|"
  "xsub_t24_s2025|ntu120|xsub|24|2025|"
  "xset_t24_s2025|ntu120|xset|24|2025|"
  "xsub_t16_s42|ntu120|xsub|16|42|"
  "xset_t16_s42|ntu120|xset|16|42|"
  "xsub_t16_s28|ntu120|xsub|16|28|"
  "xset_t16_s28|ntu120|xset|16|28|"
  "xsub_t16_s128|ntu120|xsub|16|128|"
  "xset_t16_s128|ntu120|xset|16|128|"
  "xsub_t16_s2025|ntu120|xsub|16|2025|"
  "xset_t16_s2025|ntu120|xset|16|2025|"
)
NTU60=(
  "ntu60_xsub_t32_s42|ntu60|xsub|32|42|"
  "ntu60_xview_t32_s42|ntu60|xview|32|42|"
  "ntu60_xsub_t32_s28|ntu60|xsub|32|28|"
  "ntu60_xview_t32_s28|ntu60|xview|32|28|"
  "ntu60_xsub_t32_s128|ntu60|xsub|32|128|"
  "ntu60_xview_t32_s128|ntu60|xview|32|128|"
  "ntu60_xsub_t32_s2025|ntu60|xsub|32|2025|"
  "ntu60_xview_t32_s2025|ntu60|xview|32|2025|"
  "ntu60_xsub_t24_s42|ntu60|xsub|24|42|"
  "ntu60_xview_t24_s42|ntu60|xview|24|42|"
  "ntu60_xsub_t24_s28|ntu60|xsub|24|28|"
  "ntu60_xview_t24_s28|ntu60|xview|24|28|"
  "ntu60_xsub_t24_s128|ntu60|xsub|24|128|"
  "ntu60_xview_t24_s128|ntu60|xview|24|128|"
  "ntu60_xsub_t24_s2025|ntu60|xsub|24|2025|"
  "ntu60_xview_t24_s2025|ntu60|xview|24|2025|"
  "ntu60_xsub_t16_s42|ntu60|xsub|16|42|"
  "ntu60_xview_t16_s42|ntu60|xview|16|42|"
  "ntu60_xsub_t16_s28|ntu60|xsub|16|28|"
  "ntu60_xview_t16_s28|ntu60|xview|16|28|"
  "ntu60_xsub_t16_s128|ntu60|xsub|16|128|"
  "ntu60_xview_t16_s128|ntu60|xview|16|128|"
  "ntu60_xsub_t16_s2025|ntu60|xsub|16|2025|"
  "ntu60_xview_t16_s2025|ntu60|xview|16|2025|"
)
# Editor priority 3 and Reviewer 5 comments 2 and 6.  NTU120 X-Sub, 32 frames,
# seeds 42 and 28, every other hyperparameter frozen, so each variant is
# compared with the full model trained on the same seeds and budget.
ABL=(
  "abl_vanilla_s42|ntu120|xsub|32|42|--variant vanilla"
  "abl_no_temb_s42|ntu120|xsub|32|42|--variant no_temb"
  "abl_no_jemb_s42|ntu120|xsub|32|42|--variant no_jemb"
  "abl_cls_only_s42|ntu120|xsub|32|42|--variant cls_only"
  "abl_avg_only_s42|ntu120|xsub|32|42|--variant avg_only"
  "abl_two_bodies_s42|ntu120|xsub|32|42|--body-mode two"
  "abl_uniform_s42|ntu120|xsub|32|42|--sampling uniform"
  "abl_vanilla_s28|ntu120|xsub|32|28|--variant vanilla"
  "abl_no_temb_s28|ntu120|xsub|32|28|--variant no_temb"
  "abl_no_jemb_s28|ntu120|xsub|32|28|--variant no_jemb"
  "abl_cls_only_s28|ntu120|xsub|32|28|--variant cls_only"
  "abl_avg_only_s28|ntu120|xsub|32|28|--variant avg_only"
  "abl_two_bodies_s28|ntu120|xsub|32|28|--body-mode two"
  "abl_uniform_s28|ntu120|xsub|32|28|--sampling uniform"
)

case "$BLOCK" in
  main32)  QUEUE=("${MAIN32[@]}") ;;
  support) QUEUE=("${SUPPORT[@]}") ;;
  ntu60)   QUEUE=("${NTU60[@]}") ;;
  abl)     QUEUE=("${ABL[@]}") ;;
  # Priority order, for running BLOCK=all across several capped sessions:
  # main32 is the revision itself; support is Reviewer 7's named 16/24 seeds;
  # abl is the Editor's request; ntu60 goes last because it is the only block
  # with a zero-cost fallback (report Table 1 as a labelled point estimate).
  all)     QUEUE=("${MAIN32[@]}" "${SUPPORT[@]}" "${ABL[@]}" "${NTU60[@]}") ;;
  *) echo "Unknown BLOCK: $BLOCK" >&2; exit 1 ;;
esac

mkdir -p "$OUTPUT_ROOT"
echo "Queue: $BLOCK (${#QUEUE[@]} runs)   GPUs: $N_GPU   out: $OUTPUT_ROOT"
echo

launch() {
  local entry="$1" gpu="$2" track="$3"
  IFS='|' read -r name dataset protocol frames seed extra <<<"$entry"
  local outdir="$OUTPUT_ROOT/$name"
  local pkl; [[ "$dataset" == "ntu60" ]] && pkl="$PKL60" || pkl="$PKL120"

  local bias=()
  [[ "$track" == "yes" ]] && bias=(--track-test-for-bias-analysis)

  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES="$gpu" python -u "$SCRIPT" \
    --pkl "$pkl" \
    --dataset "$dataset" \
    --protocol "$protocol" \
    --frames "$frames" \
    --seed "$seed" \
    --micro-batch "$MICRO_BATCH" \
    --accumulation-steps "$ACCUMULATION_STEPS" \
    --workers "$WORKERS" \
    "${bias[@]}" \
    --outdir "$outdir" \
    $extra \
    > "$OUTPUT_ROOT/${name}.log" 2>&1 &
  echo "  launched $name on gpu $gpu (pid $!)${bias:+  [+bias tracking]}"
}

gpu=0
inflight=0
launched=0
for entry in "${QUEUE[@]}"; do
  name="${entry%%|*}"

  if [[ -f "$OUTPUT_ROOT/$name/results.json" ]]; then
    echo "  skip $name -- results.json already present"
    continue
  fi

  case "$TRACK_BIAS" in
    all)   track=yes ;;
    first) [[ $launched -eq 0 ]] && track=yes || track=no ;;
    *)     track=no ;;
  esac

  launch "$entry" "$gpu" "$track"
  launched=$(( launched + 1 ))
  gpu=$(( (gpu + 1) % N_GPU ))
  inflight=$(( inflight + 1 ))

  # Keep exactly N_GPU runs in flight; wait for one to finish before the next.
  # A failed run must not abort the queue -- the report at the end names it.
  if (( inflight >= N_GPU )); then
    wait -n || true
    inflight=$(( inflight - 1 ))
  fi
done

wait || true
echo
echo "Queue finished. Results:"
for entry in "${QUEUE[@]}"; do
  name="${entry%%|*}"
  f="$OUTPUT_ROOT/$name/results.json"
  if [[ -f "$f" ]]; then
    python - "$f" "$name" <<'PY' || echo "  $(basename "$(dirname "$1")")  -- results.json unreadable"
import json, sys
name = sys.argv[2]
try:
    r = json.load(open(sys.argv[1]))
    print(f"  {name:22s} top1={r['official_top1']:.2f}%  "
          f"bal={r['official_balanced_accuracy']:.2f}%  epoch={r['selected_epoch']}")
except Exception as exc:
    print(f"  {name:22s} -- incomplete results.json ({type(exc).__name__})")
PY
  else
    echo "  $name  -- did not finish"
  fi
done
