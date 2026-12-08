# Training CD-Former (baseline, head reset and ablations)

`cdformer_train.py` trains one run of CD-Former under the protocol used for the
Scientific Reports revision:

- **Validation is held out from the official training partition** (whole subjects
  for X-Sub and X-View, whole setups for X-Set). It is used for early stopping and
  checkpoint selection.
- **The official test partition is evaluated once**, at the end, with the
  checkpoint selected on validation.
- **Every run is independent.** Stage 2 of the head-reset schedule always starts
  from the stage-1 checkpoint of the same run folder, never from another run or
  another protocol.

| Validation held out from training | |
|---|---|
| NTU RGB+D 120 X-Sub | subjects 1, 9, 13, 45, 56, 85 |
| NTU RGB+D 120 X-Set | setups 8, 16, 30 |
| NTU RGB+D 60 X-Sub | subjects 4, 5, 27 |
| NTU RGB+D 60 X-View | subjects 1, 6, 7, 30 |

## Configurations

- `baseline`: one stage from scratch, no label smoothing, no temporal token dropout,
  no temporal jitter.
- `headreset`: stage 1 from scratch with label smoothing 0.1, temporal token dropout
  0.2 and temporal jitter ±6; stage 2 re-initialises the classification head and
  freezes the encoder for its first 15 epochs.

- Training-recipe comparisons retain the two-stage schedule and maximum budget
  of `headreset`:

| `--config` | Change from `headreset` |
|---|---|
| `reset_no_freeze` | head reset in stage 2, encoder never frozen |
| `no_reset_no_freeze` | stage 2 without head reset or freezing (extended training, same LR restart) |

- Architectural ablations use the one-stage `baseline` recipe, with no label
  smoothing, temporal dropout, temporal jitter, head reset or encoder freezing.
  Each variant changes only the indicated architectural component(s).

| `--config` | Change from `baseline` |
|---|---|
| `notemb` | no temporal embedding |
| `nojemb` | no joint embedding |
| `noemb` | neither embedding |
| `poolcls` | CLS token only |
| `poolavg` | average of the tokens only, no CLS token |

All configurations: AdamW (lr 8e-3, weight decay 0.1), cosine schedule, effective batch 400
(20 × 20 accumulation), up to 200 epochs per stage, patience 30.

## Seeds

The main training-configuration comparisons use seeds **42, 28, 128 and 2025**.
The architectural comparisons use seeds **28 and 128** on NTU RGB+D 120 at
32 frames, for both X-Sub and X-Set, against the baseline with the same seeds.


## Run

```bash
python cdformer_train.py --pkl ntu120_3danno.pkl --dataset NTU120 --protocol xsub \
    --frames 32 --config headreset --seed 42 --out runs
```

All main runs (`BLOCK=main`, the default: baseline, head reset, reset without
freezing, and continued training without reset/freezing; NTU120 X-Sub/X-Set and
NTU60 X-Sub/X-View, 16/24/32 frames, the four seeds):

```bash
PKL120=ntu120_3danno.pkl PKL60=ntu60_3danno.pkl OUT=runs_revision_baseline bash run_all.sh
```

Architectural ablations (NTU120, 32 frames, X-Sub and X-Set, seeds 28 and 128:
20 runs):

```bash
BLOCK=abl PKL120=ntu120_3danno.pkl OUT=runs_revision_baseline bash run_all.sh
```

Matched baseline references only (four runs):

```bash
BLOCK=main DATASETS=NTU120 FRAMES=32 SEEDS="28 128" CONFIGS=baseline PKL120=ntu120_3danno.pkl OUT=runs_revision_baseline bash run_all.sh
```

Only NTU RGB+D 60 main runs:

```bash
DATASETS=NTU60 PKL60=ntu60_3danno.pkl OUT=runs_revision_baseline bash run_all.sh
```

Use a fresh output directory for the corrected architectural protocol, because
older run directories may contain outputs from a different recipe. This code
release specifies the reproduction protocol; it does not reconstruct missing
historical execution records.

The script prints one line per epoch (`E001  val_acc=81.23`) and, at the end, the
test accuracy once. Each run folder holds `stage1_best.pth` (head reset only),
`best_model.pth` (each checkpoint stores its dataset, protocol, frames,
config and seed), `predictions.npz` (test `sample_ids`, `targets`, `predictions`)
and `config.json` (settings, split sizes and SHA-256 of the checkpoints).

The NTU RGB+D annotations (PySKL `ntu120_3danno.pkl` / `ntu60_3danno.pkl`) are not
redistributed; request the dataset from the ROSE Lab.
