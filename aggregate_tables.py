#!/usr/bin/env python3
"""Aggregate per-run results into the manuscript tables.

Reads every runs/<name>/results.json written by train_cdformer_heldout.py and
prints one row per (dataset, protocol, frames) with the mean and standard
deviation over its seeds, naming the seeds that went into each aggregate.

Every value in the manuscript comes from this script's output, so the mapping
from a reported mean +/- SD to its constituent files is mechanical rather than
recalled.  Reporting the metric name per column is enforced: Top-1 and balanced
accuracy are printed as separate columns and never combined.

    python aggregate_tables.py --runs runs/
    python aggregate_tables.py --runs runs/ --csv manifest_values.csv
"""

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

RUN_NAME = re.compile(
    r"^(?P<prefix>ntu60_)?(?P<protocol>xsub|xset|xview)_t(?P<frames>\d+)_s(?P<seed>\d+)"
)


def parse_run_name(name):
    m = RUN_NAME.match(name)
    if not m:
        return None
    return {
        "dataset": "ntu60" if m.group("prefix") else "ntu120",
        "protocol": m.group("protocol"),
        "frames": int(m.group("frames")),
        "seed": int(m.group("seed")),
    }


def collect(runs_dir):
    groups = defaultdict(list)
    skipped = []
    for d in sorted(Path(runs_dir).iterdir()):
        if not d.is_dir():
            continue
        f = d / "results.json"
        if not f.exists():
            skipped.append((d.name, "no results.json"))
            continue
        r = json.loads(f.read_text())
        if r.get("__template__") is not None:
            skipped.append((d.name, "template, not a completed run"))
            continue
        if r.get("official_top1") is None:
            skipped.append((d.name, "official_top1 is null"))
            continue
        meta = parse_run_name(d.name) or {
            "dataset": r.get("dataset"),
            "protocol": r.get("protocol"),
            "frames": r.get("frames"),
            "seed": r.get("seed"),
        }
        # Trust the file over the directory name where they disagree.
        for k in ("dataset", "protocol", "frames", "seed"):
            if r.get(k) is not None:
                meta[k] = r[k]
        key = (meta["dataset"], meta["protocol"], meta["frames"], r.get("variant", "full"))
        groups[key].append((d.name, meta["seed"], r))
    return groups, skipped


def summarise(values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, sd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs", help="directory holding the run directories")
    p.add_argument("--csv", help="also write the aggregates to this CSV")
    a = p.parse_args()

    groups, skipped = collect(a.runs)
    if not groups:
        raise SystemExit(f"No completed runs found under {a.runs}/")

    rows = []
    header = (
        f"{'dataset':8} {'proto':6} {'f':>3} {'variant':10} {'n':>2}  "
        f"{'Top-1 (mean +/- SD)':>22}  {'Balanced (mean +/- SD)':>24}  seeds"
    )
    print(header)
    print("-" * len(header))

    for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], k[3])):
        dataset, protocol, frames, variant = key
        entries = sorted(groups[key], key=lambda e: e[1])
        seeds = [e[1] for e in entries]
        top1 = [e[2]["official_top1"] for e in entries]
        bal = [
            e[2]["official_balanced_accuracy"]
            for e in entries
            if e[2].get("official_balanced_accuracy") is not None
        ]

        t_mean, t_sd = summarise(top1)
        if bal:
            b_mean, b_sd = summarise(bal)
            b_txt = f"{b_mean:.2f} +/- {b_sd:.2f}"
        else:
            b_mean = b_sd = None
            b_txt = "n/a"

        print(
            f"{dataset:8} {protocol:6} {frames:3d} {variant:10} {len(top1):2d}  "
            f"{t_mean:10.2f} +/- {t_sd:<8.2f}  {b_txt:>24}  "
            f"{', '.join(str(s) for s in seeds)}"
        )
        rows.append(
            {
                "dataset": dataset,
                "protocol": protocol,
                "frames": frames,
                "variant": variant,
                "n_seeds": len(top1),
                "seeds": " ".join(str(s) for s in seeds),
                "top1_mean": round(t_mean, 4),
                "top1_sd": round(t_sd, 4),
                "balanced_mean": round(b_mean, 4) if b_mean is not None else "",
                "balanced_sd": round(b_sd, 4) if b_sd is not None else "",
                "run_directories": " ".join(e[0] for e in entries),
            }
        )

    bias = [
        (e[0], e[2]["selection_bias_analysis"])
        for g in groups.values()
        for e in g
        if e[2].get("selection_bias_analysis", {}).get("inflation_if_selected_on_official")
        is not None
    ]
    if bias:
        print("\nSelection-bias measurement (runs with --track-test-for-bias-analysis):")
        for name, b in bias:
            print(
                f"  {name:24} official_top1={b['official_at_selected_epoch']:.2f}  "
                f"best_over_epochs={b['best_official_over_epochs']:.2f}  "
                f"inflation={b['inflation_if_selected_on_official']:+.2f} points"
            )

    if skipped:
        print("\nNot aggregated:")
        for name, why in skipped:
            print(f"  {name:24} {why}")

    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote {a.csv} ({len(rows)} aggregates)")


if __name__ == "__main__":
    main()
