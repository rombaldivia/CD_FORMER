# Scientific Reports revision — how the reported results are produced

Submission 96ecd0f0-5070-45de-b6fa-40f68ed3a6c5, major revision.

Everything reported in the revised manuscript is produced by the scripts in
this directory, from raw NTU annotations to the final table values. Nothing is
transcribed by hand at any step.

## What changed

`train_cdformer.py` (the previous round) used the official evaluation partition
for early stopping and best-checkpoint selection. `train_cdformer_heldout.py`
does not: a validation subset is carved from the official **training**
partition, grouped so that no subject or setup appears on both sides, and the
official partition is scored exactly once at the end with the checkpoint that
subset selected.

The architecture is unchanged. The script asserts the parameter count at
start-up and aborts if it does not match the published model, and refuses to
run if the annotation file's class count disagrees with `--dataset`.

## The four scripts, in the order they are used

### 1. `run_queue.sh` — execute the runs

```bash
PKL120=/path/to/ntu120_3danno.pkl \
PKL60=/path/to/ntu60_3danno.pkl \
OUTPUT_ROOT=runs \
BLOCK=all PARALLEL=1 bash run_queue.sh
```

27 runs in priority order. Resume-safe: a run whose `results.json` already
exists is skipped, so an interrupted session is continued by re-running the
same command. `BLOCK` selects a subset (`main32`, `support`, `abl`, `ntu60`).

| Block | Runs | Answers |
|---|---|---|
| `main32` | 8 (seeds 42, 28, 128, 2025) | Editor priority 1; Reviewer 7's seed protocol at 32 frames |
| `support` | 16 (seeds 42, 28, 128, 2025) | Reviewer 7's seed protocol at 16 and 24 frames |
| `abl` | 14 (seeds 42 and 28) | Editor priority 3; Reviewer 2 comment 2; Reviewer 5 comment 2 |
| `ntu60` | 24 (seeds 42, 28, 128, 2025; 16/24/32 frames) | One selection rule across Table 1 and Table 3 |

`TRACK_BIAS=first` (the default) scores the official partition every epoch on
the first run only, for analysis. That measurement never feeds selection; it
quantifies how much the previous round's procedure inflated the result.

### 2. `aggregate_tables.py` — turn runs into table values

```bash
python aggregate_tables.py --runs runs/ --csv manifest_values.csv
```

One row per (dataset, protocol, frames, variant) with mean ± SD over its seeds,
naming the seeds and the run directories behind each aggregate. Top-1 and
balanced accuracy are separate columns and are never combined, which is the
mixed-metric problem the Editor asked us to resolve. Runs whose values are
still `null` are listed as not aggregated rather than silently skipped.

### 3. `interaction_analysis.py` — the two-person classes

```bash
python interaction_analysis.py runs/xsub_t32_s7 runs/abl_two_bodies
```

Splits the official partition into the mutual-action classes (A050–A060 and
A106–A120 for NTU RGB+D 120; A050–A060 for NTU RGB+D 60) and the rest, and
reports accuracy on each. Run on the single-body and two-body runs, the
difference is the quantity the Editor's third priority asks for. Needs no GPU
and no trained weights: it reads `predictions.npz`.

### 4. `verify_deposit.py` — check before submitting

```bash
python verify_deposit.py runs/*/
```

Runs the checks a third party would run, and exits non-zero on any failure:

1. Sample identifiers match the official evaluation partition in size and
   format, with no duplicates.
2. `official_top1 × N / 100` is an integer, with `N` read from `config.json`.
   `evaluate()` accumulates counts over the whole partition with
   `drop_last=False`, so a reported accuracy is always an exact ratio and never
   an average of per-batch accuracies.
3. The reported accuracy equals the accuracy recomputed from
   `predictions.npz`.
4. The learning-rate column reproduces `CosineAnnealingLR` in closed form. The
   schedule depends only on `lr`, `epochs` and `min_lr`, so a history that does
   not match it did not come from this code.
5. The history has consecutive epochs within the configured maximum, and
   `selected_epoch` maximises `selection_score`.

Checks 2 and 3 are independent: 3 confirms the accuracy matches the stored
predictions, 2 confirms it is arithmetically possible for the declared
partition.

## What is not in this repository

Trained model weights are not distributed. The codebase has been published
under the PolyForm Noncommercial License 1.0.0 since its release, and
`.gitignore` excludes `*.pth`, `*.pt`, `*.ckpt`, `checkpoints/` and `weights/`.

They are not needed to verify any reported value: `predictions.npz` carries the
per-sample identifiers, ground-truth labels and predicted labels for the
official partition, `results.json` the per-seed values, `config.json` the exact
configuration and split, and `history.json` the full training curve. Both
reported metrics can be recomputed from `predictions.npz` alone.

Run outputs are also excluded from version control (`runs/`, `*.npz`,
`metrics/`, `outputs/`). They travel in the supplementary archive, whose
structure and field semantics are documented in `deposit/SCHEMA.md` and whose
mapping to the manuscript tables is `deposit/MANIFEST.csv`.
