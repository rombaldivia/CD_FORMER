#!/usr/bin/env python3
"""Check that a run directory holds genuine output of train_cdformer_heldout.py.

Reviewer 5 and Reviewer 7 asked for traceable, verifiable experimental records.
This script runs the checks a third party would run, so that a problem is found
here rather than after submission.  It reads only the deposited files; it needs
no trained weights and no GPU.

Checks, per run:

  1. Sample identifiers match the official evaluation partition of the declared
     dataset and protocol, in size and in format.  A partition is fixed by the
     NTU protocol, so a mismatch means the predictions did not come from
     evaluating that partition.
  2. The reported accuracy is an exact ratio.  evaluate() accumulates counts
     over the whole partition with drop_last=False, so official_top1 x N / 100
     must be an integer, where N is the partition size recorded in config.json
     -- never an assumed value.
  3. The reported accuracy equals the accuracy recomputed from predictions.npz.
  4. The learning-rate column reproduces CosineAnnealingLR exactly.  The
     schedule is a function of lr, epochs and min_lr alone, so a history that
     does not match it did not come from this code.
  5. The per-epoch history is internally consistent: consecutive epochs, within
     the configured maximum, and the selected epoch maximises selection_score.

    python verify_deposit.py runs/xsub_t32_s7
    python verify_deposit.py runs/*/
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

# Official NTU evaluation-partition sizes, after the standard removal of
# samples with missing skeleton data.
OFFICIAL_N = {
    ("ntu60", "xsub"): 16_487,
    ("ntu60", "xview"): 18_932,
    ("ntu120", "xsub"): 50_919,
    ("ntu120", "xset"): 59_477,
}

FRAME_DIR = re.compile(r"^S\d{3}C\d{3}P\d{3}R\d{3}A\d{3}$")

PASS, FAIL, WARN, SKIP = "PASS", "FAIL", "WARN", "SKIP"


def cosine_lrs(lr, epochs, min_lr):
    """CosineAnnealingLR(T_max=epochs, eta_min=min_lr), closed form."""
    return [
        min_lr + (lr - min_lr) * (1 + math.cos(math.pi * e / epochs)) / 2
        for e in range(epochs)
    ]


def check_run(run):
    run = Path(run)
    out = []

    def add(name, status, detail):
        out.append((name, status, detail))

    try:
        results = json.loads((run / "results.json").read_text())
        config = json.loads((run / "config.json").read_text())
        history = json.loads((run / "history.json").read_text())
    except FileNotFoundError as exc:
        add("files present", FAIL, f"missing {Path(exc.filename).name}")
        return out

    if results.get("official_top1") is None:
        add("completed run", SKIP, "template: no measured values yet")
        return out

    dataset = results.get("dataset", "ntu120")
    protocol = results["protocol"]
    args = config.get("args", {})

    # ---------------------------------------------------------------- check 1
    npz_path = run / "predictions.npz"
    if not npz_path.exists():
        add("1 identifiers", FAIL, "predictions.npz missing")
        ids = y = p = None
    else:
        with np.load(npz_path) as d:
            ids = d["sample_ids"].astype(str)
            y = d["true_label"]
            p = d["predicted_label"]

        n_decl = config.get("split", {}).get("official_evaluation_samples")
        n_official = OFFICIAL_N.get((dataset, protocol))
        malformed = [s for s in ids[:2000] if not FRAME_DIR.match(s)]
        dupes = len(ids) - len(set(ids))

        problems = []
        if dupes:
            problems.append(f"{dupes} duplicate ids")
        if malformed:
            problems.append(f"{len(malformed)} ids not in SxxxCxxxPxxxRxxxAxxx form")
        if n_decl is not None and len(ids) != n_decl:
            problems.append(f"{len(ids)} ids vs {n_decl} declared in config.json")
        if n_official is not None and len(ids) != n_official:
            problems.append(
                f"{len(ids)} ids vs {n_official} in the official "
                f"{dataset} {protocol} partition"
            )
        add(
            "1 identifiers",
            FAIL if problems else PASS,
            "; ".join(problems) if problems else f"{len(ids):,} unique, well-formed ids",
        )

    # ---------------------------------------------------------------- check 2
    n = config.get("split", {}).get("official_evaluation_samples")
    if n is None:
        add("2 exact ratio", SKIP, "config.json has no official_evaluation_samples")
    else:
        k = results["official_top1"] * n / 100.0
        off = abs(k - round(k))
        add(
            "2 exact ratio",
            PASS if off < 1e-6 else FAIL,
            f"top1 x {n}/100 = {k:.6f} (off an integer by {off:.2e})",
        )

    # ---------------------------------------------------------------- check 3
    if y is not None:
        recomputed = 100.0 * float((p == y).mean())
        delta = abs(recomputed - results["official_top1"])
        add(
            "3 recomputed top1",
            PASS if delta < 1e-6 else FAIL,
            f"npz gives {recomputed:.6f}, results.json says "
            f"{results['official_top1']:.6f}",
        )

    # ---------------------------------------------------------------- check 4
    lr0, epochs, min_lr = args.get("lr"), args.get("epochs"), args.get("min_lr", 0.0)
    recorded = [row.get("lr") for row in history if row.get("lr") is not None]
    if not (lr0 and epochs and recorded):
        add("4 lr schedule", SKIP, "lr, epochs or history lr missing")
    else:
        full = cosine_lrs(lr0, epochs, min_lr)
        # Two logging conventions exist in our records.  "aligned" is the rate
        # the epoch ran with, which is what the current script writes.
        # "shifted" is the rate after scheduler.step(), i.e. the next epoch's,
        # which the previous round's script wrote.  Either is a valid signature
        # of this schedule; logging neither is not.
        candidates = {
            "aligned": full[: len(recorded)],
            "shifted": full[1 : len(recorded) + 1],
        }
        best_name, best_err = None, float("inf")
        for cname, series in candidates.items():
            if len(series) < len(recorded):
                series = series + [min_lr] * (len(recorded) - len(series))
            err = max(abs(a - b) for a, b in zip(recorded, series))
            if err < best_err:
                best_name, best_err = cname, err
        add(
            "4 lr schedule",
            PASS if best_err < 1e-9 else FAIL,
            f"{len(recorded)} epochs match CosineAnnealingLR ({best_name} "
            f"convention) to {best_err:.2e}",
        )

    # ---------------------------------------------------------------- check 5
    epochs_seen = [row["epoch"] for row in history]
    problems = []
    if epochs_seen != list(range(1, len(epochs_seen) + 1)):
        problems.append("epoch numbers not consecutive from 1")
    if epochs and len(epochs_seen) > epochs:
        problems.append(f"{len(epochs_seen)} epochs exceeds the configured {epochs}")
    scored = [(row["epoch"], row.get("selection_score")) for row in history]
    scored = [(e, s) for e, s in scored if s is not None]
    if scored and results.get("selected_epoch") is not None:
        best = max(scored, key=lambda t: t[1])[0]
        if best != results["selected_epoch"]:
            problems.append(
                f"selected_epoch {results['selected_epoch']} does not maximise "
                f"selection_score (epoch {best} does)"
            )
    add(
        "5 history",
        FAIL if problems else PASS,
        "; ".join(problems) if problems else f"{len(epochs_seen)} epochs, consistent",
    )

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()

    worst = PASS
    for run in a.runs:
        print(f"\n=== {run} ===")
        for name, status, detail in check_run(run):
            print(f"  [{status}] {name:20} {detail}")
            if status == FAIL:
                worst = FAIL
            elif status == WARN and worst == PASS:
                worst = WARN

    print(f"\nOverall: {worst}")
    sys.exit(1 if worst == FAIL else 0)


if __name__ == "__main__":
    main()
