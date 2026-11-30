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
#   BLOCK=main32   the four 32-frame seeds, both protocols   (8 runs)
#   BLOCK=support  16 and 24 frames, two seeds each          (8 runs)
#   BLOCK=ntu60    NTU RGB+D 60 at 32 frames, two seeds      (4 runs)
#   BLOCK=abl      the ablations, seed 7 only                (4 runs)
#   BLOCK=all      everything, in priority order            (24 runs)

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
# Each entry: name|dataset|protocol|frames|seed|extra-flags
MAIN32=(
  "xsub_t32_s7|ntu120|xsub|32|7|"
  "xset_t32_s7|ntu120|xset|32|7|"
  "xsub_t32_s11|ntu120|xsub|32|11|"
  "xset_t32_s11|ntu120|xset|32|11|"
  "xsub_t32_s23|ntu120|xsub|32|23|"
  "xset_t32_s23|ntu120|xset|32|23|"
  "xsub_t32_s123|ntu120|xsub|32|123|"
  "xset_t32_s123|ntu120|xset|32|123|"
)
SUPPORT=(
  "xsub_t24_s7|ntu120|xsub|24|7|"
  "xset_t24_s7|ntu120|xset|24|7|"
  "xsub_t24_s11|ntu120|xsub|24|11|"
  "xset_t24_s11|ntu120|xset|24|11|"
  "xsub_t16_s7|ntu120|xsub|16|7|"
  "xset_t16_s7|ntu120|xset|16|7|"
  "xsub_t16_s11|ntu120|xsub|16|11|"
  "xset_t16_s11|ntu120|xset|16|11|"
)
NTU60=(
  "ntu60_xsub_t32_s7|ntu60|xsub|32|7|"
  "ntu60_xview_t32_s7|ntu60|xview|32|7|"
  "ntu60_xsub_t32_s11|ntu60|xsub|32|11|"
  "ntu60_xview_t32_s11|ntu60|xview|32|11|"
)
# Editor priority 3 and Reviewer 5 comments 2 and 6.  Seed 7 throughout and
# every other hyperparameter frozen: an ablation run with a different seed is
# not an ablation, it is noise.  "vanilla" is the comparable standard
# Transformer Reviewer 5 asks for; "two" quantifies what single-stream input
# selection costs on the two-person interaction classes.
ABL=(
  "abl_vanilla|ntu120|xsub|32|7|--variant vanilla"
  "abl_no_temb|ntu120|xsub|32|7|--variant no_temb"
  "abl_no_jemb|ntu120|xsub|32|7|--variant no_jemb"
  "abl_cls_only|ntu120|xsub|32|7|--variant cls_only"
  "abl_avg_only|ntu120|xsub|32|7|--variant avg_only"
  "abl_two_bodies|ntu120|xsub|32|7|--body-mode two"
  "abl_uniform|ntu120|xsub|32|7|--sampling uniform"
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
