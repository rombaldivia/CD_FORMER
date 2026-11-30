# CD-Former — experimental records for the revised manuscript

Submission ID 96ecd0f0-5070-45de-b6fa-40f68ed3a6c5, *Scientific Reports*.

This deposit contains the code, configurations, per-epoch histories, per-sample
predictions and per-seed results behind every value reported in the revised
manuscript. It replaces `metrics_CDFORMER.zip` from the previous round.

> **Lines marked `TODO` must be completed before submission.** They are facts
> only the authors can supply.

---

## 1. What changed in this revision

Early stopping and best-checkpoint selection no longer use the official
evaluation partitions. A validation subset is carved out of the official
**training** partition, grouped by subject (X-Sub) or by setup (X-Set), so no
subject or setup appears in both optimisation and validation. The official
evaluation partition is scored exactly once, at the end, with the checkpoint
that the validation subset selected.

Following Reviewer 7's proportionate protocol, the 32-frame configuration is
re-evaluated over four seeds (7, 11, 23, 123) and the 16- and 24-frame
configurations over two seeds each (7, 11). The reduced seed count for the two
supporting configurations is stated in the manuscript.

The same protocol change is applied to the NTU RGB+D 60 results, at 32 frames
over two seeds, so that every accuracy in the manuscript follows one selection
rule. NTU RGB+D 60 has X-Sub and X-View; it has no X-Set, and the protocol
names in the manuscript and in these records have been corrected accordingly.
Its X-View training partition contains only two camera groups, so a validation
subset cannot be carved by camera without discarding half the training data;
X-View is grouped by subject instead, which is leakage-free because all 40
subjects appear in every camera. `config.json` records the grouping key for
every run.

The architecture is unchanged. `train_cdformer_heldout.py` asserts the
parameter count at start-up and aborts if it does not match the published
model, and refuses to run if the annotation file's class count disagrees with
the declared dataset.

## 2. Directory layout

```
cdformer_srep_revision/
├── README.md                  this file
├── SCHEMA.md                  every field of every output file, and what writes it
├── MANIFEST.csv               directory -> manuscript table/row/column mapping
├── code/
│   ├── train_cdformer_heldout.py   revised protocol (this round)
│   ├── run_queue.sh                the run queue, as executed
│   ├── train_cdformer.py           original protocol (provenance)
│   └── graphormer_frames_reset_eval.py
└── runs/
    └── <protocol>_t<frames>_s<seed>/
        ├── results.json       final values for that run
        ├── config.json        split, complexity, hyperparameters, run independence
        ├── history.json       per-epoch training and validation curve
        └── predictions.npz    sample_ids, true_label, predicted_label
```

Directory names are literal. `xsub_t32_s7` is NTU RGB+D 120, X-Sub, 32 frames,
seed 7; NTU RGB+D 60 runs carry an `ntu60_` prefix, so `ntu60_xview_t32_s11` is
NTU RGB+D 60, X-View, 32 frames, seed 11.

## 3. Mapping to the manuscript

`MANIFEST.csv` gives one row per run with the table, row, column and the exact
metric field each reported value comes from. Every value in Table 3 is the mean
± SD over the seeds listed in that file.

## 4. Metric definitions

Two metrics are reported and they are **never mixed within a column**:

| Field in `results.json` | Definition |
|---|---|
| `official_top1` | Top-1 accuracy: correct predictions / total samples |
| `official_balanced_accuracy` | Mean per-class recall, over the class count in `num_classes` |

`num_classes` is recorded in every `results.json` and `config.json` (120 or
60). In the previous round one NTU RGB+D 60 evaluation was run with a
120-output head while only 60 classes were present, which left half the classes
with no samples: Top-1 remained valid but the macro-averaged recall was not
interpretable. The script now aborts when the annotation file's class count
disagrees with the declared dataset, so that mismatch cannot recur silently.

In the previous round some Table 2 values came from the Top-1 field and others
from the Recall / Balanced Accuracy field. Every table in the revised
manuscript now states its metric in the caption and draws it from a single
field.

Both metrics can be recomputed from `predictions.npz` alone:

```python
import numpy as np
d = np.load("predictions.npz")
y, p = d["true_label"], d["predicted_label"]
top1 = 100 * (p == y).mean()
recall = np.array([(p[y == c] == c).mean() for c in range(120) if (y == c).any()])
balanced = 100 * recall.mean()
```

## 5. Validation split

`config.json` records, for every run, the grouping key, the full list of
training groups, which groups were held out for validation, and the resulting
sample counts.

`split_seed` is 2027 in every run and is independent of the training seed, so
all seeds share one validation split and remain comparable. Only `seed` varies
between runs.

Checkpoint selection uses a three-epoch moving average of validation accuracy
rather than the single best epoch, which damps the selection noise of a small
validation subset. `selection_score` in `history.json` is that quantity.

## 6. Computational complexity

Parameters and FLOPs are computed analytically on the implemented
architecture, with one multiply-accumulate counted as two floating-point
operations:

| Dataset | Frames | Tokens | Parameters | GMACs | GFLOPs |
|---|---|---|---|---|---|
| NTU RGB+D 120 | 16 | 401 | 11,284,344 | 5.2351 | 10.4702 |
| NTU RGB+D 120 | 24 | 601 | 11,285,880 | 8.4000 | 16.8000 |
| NTU RGB+D 120 | 32 | 801 | 11,287,416 | 11.9335 | 23.8670 |
| NTU RGB+D 60 | 16 | 401 | 11,272,764 | 5.2351 | 10.4702 |
| NTU RGB+D 60 | 24 | 601 | 11,274,300 | 8.4000 | 16.7999 |
| NTU RGB+D 60 | 32 | 801 | 11,275,836 | 11.9335 | 23.8670 |

Per Transformer block: `4·N·d² + 2·N²·d + 2·N·d·d_ff` MACs, with N the token
count including the CLS token, d = 192, d_ff = 2048, over 12 layers, plus the
input projection and the classification head.

The two datasets share one backbone and differ only in the width of the
classification head: (120 − 60) × (192 + 1) = 11,580 parameters. The head
contributes 0.0001 GFLOPs or less, so the GFLOP figures are the same to four
decimal places for both datasets.

The values recorded in the previous round's CSV files (approximately 9.50M
parameters and 3.79 / 5.68 / 7.58 GFLOPs) came from a module-level profiler
that does not traverse `nn.MultiheadAttention`. PyTorch stores the fused query,
key and value projections of that module in a raw `Parameter` named
`in_proj_weight` rather than in `nn.Linear` submodules, so the profiler counted
neither those projections nor the attention matrix multiplications. The
difference is exactly the attention projections plus the block LayerNorms:
1,778,688 + 9,216 = 1,787,904, and 11,287,416 − 1,787,904 = 9,499,512 ≈ 9.50M.
The same omission explains why the profiler's FLOP estimate grew linearly with
the temporal window while the analytical count grows faster than linearly. The
architecture and the trained checkpoints are unchanged; only the complexity
reporting was corrected.

## 7. Records from the previous round

The following concern `metrics_CDFORMER.zip` as submitted in the previous
round. The affected NTU RGB+D 120 values have been superseded by the runs in
this deposit.

| Previous record | Status |
|---|---|
| `metrics_eval_Reset_24` (86.40 / 90.43) vs Table 3 (88.22 / 92.00) | TODO: state what produced each value |
| `metrics_eval_Reset_16` (empty) | Superseded by `runs/xsub_t16_*` and `runs/xset_t16_*` |
| `metrics_eval_Reset_32` (89.28 / 92.96) | Consistent with the previous Table 3; superseded |
| `metrics_eval_16/24/32` | TODO: confirm whether these are the Table 2 baseline point estimates |
| `_60` suffix in `metrics_eval_Reset*_60` | TODO: state what the suffix denotes |
| Files labelled `xset` in the NTU RGB+D 60 records | Corrected: NTU RGB+D 60 has X-Sub and X-View and no X-Set. The protocol is X-View, and the manuscript and these records now name it that way. |
| 92.00% in Table 1 (X-View, 24 f) and Table 3 (X-Set, 24 f) | Superseded: Table 1 is re-run under the revised protocol, so the two values no longer coincide. |
| NTU-120 X-Sub above NTU-60 X-Sub at 16 and 24 frames | TODO: confirm comparability; note the relative training-set sizes |

### Table 1 (NTU RGB+D 60)

The NTU RGB+D 60 results are re-run under the revised protocol at 32 frames
over two seeds, for both X-Sub and X-View, so Table 1 and Table 3 follow one
selection rule and one metric definition.

TODO: decide whether Table 1 keeps its 16- and 24-frame rows. They are not
re-run, so if they stay they must be labelled in the caption as following the
previous round's selection procedure and as not comparable with the 32-frame
row. Restricting Table 1 to 32 frames removes the inconsistency instead of
annotating it.

## 8. Not included

Trained model weights are not distributed. The codebase has been published
under the PolyForm Noncommercial License 1.0.0 since its release, with
commercial use requiring a separate agreement; the licence states that trained
weights are not distributed in the public repository.

Every reported value can be recomputed and traced to its run without them:
`predictions.npz` carries the per-sample identifiers, ground-truth labels and
predicted labels for the official evaluation partition, `results.json` the
per-seed values, `config.json` the exact configuration and split, and
`history.json` the full training curve. The authors will make the checkpoints
available to the editorial office or to reviewers under confidentiality should
direct verification be required.

Optimiser and scheduler states are also omitted; they are not required to
reproduce or verify any reported value.

## 9. Code and DOI

TODO: Zenodo DOI, minted from the GitHub release of
`https://github.com/rombaldivia/CD_FORMER`.
