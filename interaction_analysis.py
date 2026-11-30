#!/usr/bin/env python3
"""Quantify what single-stream input selection costs on two-person actions.

The Editor's third priority asks us to "quantify how single-stream input
selection affects two-person interaction classes", and Reviewer 1 (comment 3),
Reviewer 2 (comment 2) and Reviewer 5 (comment 6) each raise the same point.

This script answers it from predictions.npz alone, with no GPU and no trained
weights: it splits the official evaluation partition into the mutual-action
classes and the rest, and reports accuracy on each.  Run it on the default
single-body run and on the --body-mode two run; the difference between the two
is the requested quantity.

NTU RGB+D 120 defines its mutual actions as A050-A060 and A106-A120, which are
0-based labels 49-59 and 105-119: 26 of the 120 classes.  NTU RGB+D 60 has only
the first group, labels 49-59.

    python interaction_analysis.py runs/xsub_t32_s7 runs/abl_two_bodies
"""

import argparse
import json
from pathlib import Path

import numpy as np

MUTUAL_120 = list(range(49, 60)) + list(range(105, 120))
MUTUAL_60 = list(range(49, 60))


def mutual_labels(num_classes):
    return MUTUAL_60 if num_classes == 60 else MUTUAL_120


def analyse(run_dir):
    run = Path(run_dir)
    results = json.loads((run / "results.json").read_text())
    if results.get("official_top1") is None:
        raise SystemExit(f"{run}: results.json has no measured values yet.")

    with np.load(run / "predictions.npz") as d:
        y = d["true_label"]
        p = d["predicted_label"]

    num_classes = results.get("num_classes", 120)
    mutual = np.isin(y, mutual_labels(num_classes))

    overall = 100.0 * float((p == y).mean())
    if mutual.sum() == 0:
        raise SystemExit(f"{run}: no mutual-action samples found in this partition.")

    mut = 100.0 * float((p[mutual] == y[mutual]).mean())
    sin = 100.0 * float((p[~mutual] == y[~mutual]).mean())

    # Per-class recall restricted to the mutual classes, for the worst offenders.
    per_class = []
    for c in mutual_labels(num_classes):
        m = y == c
        if m.any():
            per_class.append((c, 100.0 * float((p[m] == c).mean()), int(m.sum())))

    return {
        "run": run.name,
        "body_mode": results.get("args", {}).get("body_mode")
        or json.loads((run / "config.json").read_text())["args"].get("body_mode"),
        "num_classes": num_classes,
        "overall": overall,
        "reported_top1": results["official_top1"],
        "mutual": mut,
        "single": sin,
        "n_mutual": int(mutual.sum()),
        "n_single": int((~mutual).sum()),
        "per_class": per_class,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="one or more run directories")
    ap.add_argument(
        "--worst", type=int, default=5, help="how many weakest mutual classes to list"
    )
    a = ap.parse_args()

    reports = [analyse(r) for r in a.runs]

    print(
        f"{'run':24} {'body':10} {'overall':>8} {'mutual':>8} {'non-mutual':>11} {'gap':>7}"
    )
    print("-" * 72)
    for r in reports:
        gap = r["mutual"] - r["single"]
        print(
            f"{r['run']:24} {str(r['body_mode']):10} {r['overall']:8.2f} "
            f"{r['mutual']:8.2f} {r['single']:11.2f} {gap:+7.2f}"
        )
        # Consistency check: the recomputed overall must equal the reported value.
        if abs(r["overall"] - r["reported_top1"]) > 1e-6:
            print(
                f"  WARNING: recomputed {r['overall']:.6f} != reported "
                f"{r['reported_top1']:.6f} in results.json"
            )

    print(
        f"\nMutual-action classes: {len(mutual_labels(reports[0]['num_classes']))} of "
        f"{reports[0]['num_classes']} ({reports[0]['n_mutual']:,} evaluation samples)"
    )

    if len(reports) >= 2:
        base, other = reports[0], reports[1]
        print(
            f"\nEffect of input selection on the mutual classes "
            f"({base['run']} -> {other['run']}): "
            f"{other['mutual'] - base['mutual']:+.2f} points, against "
            f"{other['single'] - base['single']:+.2f} on the rest."
        )

    for r in reports:
        worst = sorted(r["per_class"], key=lambda t: t[1])[: a.worst]
        print(f"\nWeakest mutual classes in {r['run']}:")
        for c, recall, n in worst:
            print(f"  A{c + 1:03d}  recall {recall:6.2f}%  ({n:,} samples)")


if __name__ == "__main__":
    main()
