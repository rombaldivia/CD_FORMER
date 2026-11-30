# File schema for each run directory

Every run of `train_cdformer_heldout.py` writes four files. This document lists
every field, what writes it, and which of them a manuscript value may be read
from.

> **No field in these files is ever filled in by hand.** The template copies
> shipped in this archive carry `null` and a `__template__` marker; those
> markers disappear only because the script overwrote the file with measured
> values. A value typed in by an author is not a measurement and must never
> appear here.

## Deterministic fields and measured fields

Every field in these files belongs to exactly one of two classes, and the
distinction is what makes the archive auditable.

**Deterministic** fields are fixed by the configuration and the architecture
before a single sample is read. They are present in the template copies with
their final values, because they cannot change when the run executes:

| Field | Determined by |
|---|---|
| `dataset`, `protocol`, `frames`, `seed`, `split_seed` | the command line |
| `parameters` | the architecture and the class count; asserted at start-up |
| `complexity.tokens`, `gmacs`, `gflops` | the analytical formula in Section 6 |
| `split.group_key`, `args.val_groups` | the dataset and protocol |
| `history[].epoch`, `history[].lr` | `CosineAnnealingLR(T_max=200, eta_min=0.0)` with `lr=0.008` |

**Measured** fields come from the run and from nothing else. They are `null` in
every template copy:

`train_loss`, `train_accuracy`, `validation_loss`, `validation_accuracy`,
`selection_score`, `selected_epoch`, `validation_score_at_selection`,
`validation_accuracy_at_selection`, `official_top1`,
`official_balanced_accuracy`, `official_loss`, every field of
`selection_bias_analysis`, every `split.*_samples` count, and the whole of
`predictions.npz`.

Two consequences worth stating, because both are checkable by a third party:

1. **A reported accuracy is always an exact ratio.** `evaluate()` accumulates
   `total_correct` and `total` over the whole partition with `drop_last=False`,
   so every accuracy in these files equals `100 × k / N` for an integer `k` and
   the partition size `N`. It is never an average of per-batch accuracies.
   Multiplying any reported accuracy by `N / 100` therefore yields an integer,
   and `N` is the partition size recorded in `config.json` — not an assumed
   value.
2. **The learning-rate column is reproducible without the data.** Re-running
   the scheduler above reproduces `history[].lr` for all 200 epochs exactly.
   A history whose learning rates do not match that schedule did not come from
   this code.

A real run stops before epoch 200 when early stopping triggers (`patience=30`),
so its `history.json` is shorter than the template's. The template carries the
full 200 rows because that is the configured maximum.

---

## `results.json` — the per-run record

One object. This is the only file a manuscript value is read from.

| Field | Written as | Meaning |
|---|---|---|
| `dataset` | `ntu120` / `ntu60` | Which dataset the run used. |
| `num_classes` | `120` / `60` | Output width, and the denominator of `official_balanced_accuracy`. |
| `protocol` | `xsub` / `xset` / `xview` | Evaluation protocol. NTU RGB+D 60 has no X-Set. |
| `frames` | `16` / `24` / `32` | Temporal window. |
| `variant` | `full` for every reported run | `full` is the published architecture; the other values exist only for the ablations. |
| `seed` | integer | Training seed. Controls weight initialisation, data order, dropout, temporal token dropout and temporal jitter. |
| `split_seed` | `2027` in every run | Seed of the validation carve. Identical across runs, so all seeds share one validation split and stay comparable. |
| `selected_epoch` | integer | The epoch whose checkpoint was chosen, by the validation subset alone. |
| `validation_score_at_selection` | percent | The three-epoch moving average of validation accuracy at that epoch; the quantity selection maximised. |
| `validation_accuracy_at_selection` | percent | Raw validation accuracy at that epoch, before smoothing. |
| **`official_top1`** | percent | **Top-1 on the official evaluation partition.** Correct predictions / total samples. Scored once, with the selected checkpoint. |
| **`official_balanced_accuracy`** | percent | **Mean per-class recall** over `num_classes`. Reported separately from Top-1 and never mixed with it inside a column. |
| `official_loss` | float | Cross-entropy on the official partition, with the same label smoothing used in training. |
| `parameters` | integer | Counted on the instantiated model. The script aborts if it does not match the published architecture. |
| `gflops`, `gmacs` | float | Analytical count on the implemented architecture, 1 MAC = 2 FLOPs. |
| `selection` | fixed sentence | States in the file itself that the official partition was scored once. |

### `selection_bias_analysis` — present only with `--track-test-for-bias-analysis`

This block exists to quantify the error corrected in this revision. The
official partition is scored every epoch **for analysis only**; those scores
never feed selection or early stopping.

| Field | Meaning |
|---|---|
| `best_official_over_epochs` | The highest official accuracy reached at any epoch — what the previous round's procedure would have reported. |
| `official_at_final_epoch` | Official accuracy at the last epoch trained. |
| `official_at_selected_epoch` | Official accuracy at the epoch the validation subset chose. Equals `official_top1`. |
| `inflation_if_selected_on_official` | `best_official_over_epochs − official_top1`. **The size of the bias this revision removes**, in accuracy points. |

---

## `config.json` — the configuration and the split

| Section | Contents |
|---|---|
| `args` | Every command-line value, including the ones left at their defaults. Supplementary Table S1 is assembled from here, so no hyperparameter has to be recalled from memory. |
| `dataset`, `num_classes`, `parameters` | As in `results.json`. |
| `complexity` | `tokens`, `gmacs`, `gflops`, and the counting convention as a sentence. |
| `split.group_key` | `subject` or `setup` — what the validation carve grouped by. |
| `split.all_training_groups` | Every group present in the official training partition. |
| `split.held_out_for_validation` | The groups held out. Identical across runs of the same dataset and protocol. |
| `split.optimisation_samples` | Clips used for gradient steps. |
| `split.validation_samples` | Clips used for selection and early stopping. |
| `split.official_evaluation_samples` | Clips in the official partition, scored once. |
| `run_independence.parameters_independently_initialised` | `true` for every reported run. |
| `run_independence.seed_controls` | What the training seed varies. |
| `run_independence.checkpoints_shared_between_runs` | `false` for every reported run: no run was initialised from another run's weights. |

The last three fields answer the question of whether the seeds are independent
with a record written at training time, rather than with an assurance written
afterwards.

---

## `history.json` — the per-epoch curve

A list, one object per epoch.

| Field | Meaning |
|---|---|
| `epoch` | 1-indexed. |
| `lr` | Learning rate at that epoch, from the cosine schedule. |
| `train_loss`, `train_accuracy` | On the optimisation subset. |
| `validation_loss`, `validation_accuracy` | On the held-out validation subset. |
| `selection_score` | The three-epoch moving average of `validation_accuracy`. The epoch that maximises this is `selected_epoch`. |
| `official_accuracy_tracking_only` | Present only with `--track-test-for-bias-analysis`. Analysis only; never used for selection. |

The file is rewritten after every epoch, so a run cut off mid-training still
leaves a readable curve up to its last completed epoch.

---

## `predictions.npz` — per-sample predictions

Three aligned arrays over the official evaluation partition, in partition
order.

| Array | dtype | Contents |
|---|---|---|
| `sample_ids` | `<U20` | NTU clip identifiers, e.g. `S001C001P001R001A001`. |
| `true_label` | `int64` | Ground-truth class index, 0-based. |
| `predicted_label` | `int64` | Predicted class index, 0-based. |

Both reported metrics can be recomputed from this file alone, without the
trained weights:

```python
import numpy as np
d = np.load("predictions.npz")
y, p = d["true_label"], d["predicted_label"]
n = 120  # or 60 -- see num_classes in results.json

top1 = 100 * (p == y).mean()
recall = np.array([(p[y == c] == c).mean() for c in range(n) if (y == c).any()])
balanced = 100 * recall.mean()
```

Any per-class analysis in the manuscript — the confusion matrix, per-class
recall, the mutual-action classes — is derived from these arrays, so each such
figure is reproducible from the archive.

---

## Aggregating to the manuscript tables

A reported mean ± SD is computed over the `official_top1` values of the runs
that `MANIFEST.csv` lists for that row and column:

```python
import json, glob, statistics
runs = sorted(glob.glob("runs/xsub_t32_s*/results.json"))
vals = [json.load(open(f))["official_top1"] for f in runs]
print(f"{statistics.mean(vals):.2f} +/- {statistics.stdev(vals):.2f}  (n={len(vals)})")
```

The seeds behind every aggregate are named in `MANIFEST.csv`, so each `±` in
the manuscript resolves to a specific set of files in this archive.
