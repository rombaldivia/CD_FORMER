#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train CD-Former with an INDEPENDENT validation subset (NTU RGB+D 120 and 60).

Difference from train_cdformer.py
---------------------------------
The original script used the official evaluation partition (xsub_val / xset_val
in the PySKL annotations) for early stopping and best-checkpoint selection.
Reviewers 2, 5, 6 and 7 and the Editor asked for that to change.

Here the official evaluation partition is NEVER touched during model
development.  A validation subset is carved out of the official TRAINING
partition, grouped so that no subject or setup appears in both optimisation
and validation.  Early stopping and checkpoint selection use that subset
alone.  The official evaluation partition is scored exactly once, at the end,
with the selected checkpoint.

Protocols
---------
    ntu120   xsub (53 training subjects)   xset (16 training setups)
    ntu60    xsub (20 training subjects)   xview (cameras 2 and 3 train)

NTU RGB+D 60 has X-Sub and X-View; it has no X-Set.  The X-View training
partition contains only two camera groups, so a validation subset cannot be
carved by camera without discarding half the training data.  X-View is
therefore grouped BY SUBJECT: all 40 subjects appear in every camera, so
holding out subjects gives an independent subset with no leakage.

THE ARCHITECTURE IS UNCHANGED.  With --variant full (the default) the model is
bit-identical to train_cdformer.py: d_model=192, heads=8, layers=12,
d_ff=2048, Post-LN, CLS + average fusion.  Only the classification head
differs in width between the two datasets (120 vs 60 outputs).  The script
asserts the parameter count and prints the analytical complexity, so every run
carries its own traceability record.

Usage
-----
    python train_cdformer_heldout.py --pkl ntu120_3danno.pkl --dataset ntu120 \
        --protocol xsub --frames 32 --seed 7 --outdir runs/xsub_t32_s7

    python train_cdformer_heldout.py --pkl ntu60_3danno.pkl --dataset ntu60 \
        --protocol xview --frames 32 --seed 7 --outdir runs/ntu60_xview_t32_s7

Reviewer 7's seed protocol: four seeds at 32 frames, two seeds at 16 and 24.
Use the SAME --split-seed for every run so all seeds share one validation
split; vary only --seed.
"""

import argparse
import json
import math
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


# Parameter counts of the published architecture, by class count and temporal
# window.  The two datasets differ only in the width of the classification
# head: (120 - 60) * (d_model + 1) = 60 * 193 = 11,580 parameters.
EXPECTED_PARAMS = {
    120: {16: 11_284_344, 24: 11_285_880, 32: 11_287_416},
    60: {16: 11_272_764, 24: 11_274_300, 32: 11_275_836},
}

# Which protocols each dataset defines, and how the validation subset is
# grouped.  NTU-60 X-View is grouped by subject -- see the module docstring.
DATASET_PROTOCOLS = {
    "ntu120": {
        "num_classes": 120,
        "protocols": {
            "xsub": {"group_key": "subject", "default_val_groups": 6},
            "xset": {"group_key": "setup", "default_val_groups": 3},
        },
    },
    "ntu60": {
        "num_classes": 60,
        "protocols": {
            "xsub": {"group_key": "subject", "default_val_groups": 3},
            "xview": {"group_key": "subject", "default_val_groups": 4},
        },
    },
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# Complexity, computed analytically on the implemented architecture.
# Convention: one multiply-accumulate equals two floating-point operations.
# --------------------------------------------------------------------------
def analytical_complexity(frames, num_joints, d_model, heads, layers, d_ff, num_classes):
    n = frames * num_joints + 1  # joint-frame tokens plus the CLS token
    per_block = (
        4 * n * d_model * d_model          # Q, K, V and output projections
        + 2 * n * n * d_model              # QK^T and AV
        + 2 * n * d_model * d_ff           # feed-forward
    )
    macs = per_block * layers
    macs += frames * num_joints * 3 * d_model  # input projection
    macs += d_model * num_classes              # classification head
    return {
        "tokens": n,
        "gmacs": macs / 1e9,
        "gflops": 2 * macs / 1e9,
        "convention": "1 MAC = 2 FLOPs; analytical count on the implemented architecture",
    }


# --------------------------------------------------------------------------
# Dataset.  Preprocessing is unchanged except for the two options the
# reviewers asked to compare (--sampling, --body-mode), whose defaults
# reproduce the published behaviour exactly.
# --------------------------------------------------------------------------
class NTUDataset(Dataset):
    def __init__(
        self,
        annotations,
        indices,
        frames=32,
        training=False,
        temporal_dropout=0.0,
        temporal_jitter=0,
        sampling="center",
        body_mode="first",
    ):
        self.annotations = annotations
        self.indices = list(indices)
        self.frames = int(frames)
        self.training = bool(training)
        self.temporal_dropout = float(temporal_dropout)
        self.temporal_jitter = int(temporal_jitter)
        self.sampling = sampling
        self.body_mode = body_mode

    def __len__(self):
        return len(self.indices)

    def _fixed_window(self, kp):
        length = kp.shape[0]
        if self.sampling == "uniform" and length > self.frames:
            idx = np.linspace(0, length - 1, self.frames).round().astype(int)
            return kp[idx]
        if length >= self.frames:
            start = (length - self.frames) // 2
            return kp[start:start + self.frames]
        pad = np.repeat(kp[-1][None], self.frames - length, axis=0)
        return np.concatenate([kp, pad], axis=0)

    def _select_bodies(self, kp):
        """kp arrives as [M, T, J, 3]."""
        if kp.shape[0] == 1:
            return kp[0], None
        if self.body_mode == "first":
            return kp[0], None
        if self.body_mode == "max_motion":
            # Rank tracks by total inter-frame displacement; answers Reviewer 1's
            # question about the criterion for the "primary reference skeleton".
            energy = np.abs(np.diff(kp, axis=1)).sum(axis=(1, 2, 3))
            order = np.argsort(-energy)
            return kp[order[0]], None
        if self.body_mode == "two":
            energy = np.abs(np.diff(kp, axis=1)).sum(axis=(1, 2, 3))
            order = np.argsort(-energy)
            return kp[order[0]], kp[order[1]]
        raise ValueError(f"Unknown body-mode: {self.body_mode}")

    def __getitem__(self, item):
        sample = self.annotations[self.indices[item]]
        kp = np.asarray(sample["keypoint"], dtype=np.float32)

        if kp.ndim == 4:
            primary, secondary = self._select_bodies(kp)
        elif kp.ndim == 3:
            primary, secondary = kp, None
        else:
            raise ValueError(f"Unexpected keypoint shape: {kp.shape}")

        streams = [primary] if secondary is None else [primary, secondary]
        out = []
        for stream in streams:
            s = self._fixed_window(stream)
            if self.training and self.temporal_jitter > 0:
                delta = random.randint(-self.temporal_jitter, self.temporal_jitter)
                s = np.roll(s, shift=delta, axis=0)
            mean = s.mean(axis=1, keepdims=True)
            std = s.std(axis=1, keepdims=True)
            s = (s - mean) / (std + 1e-5)
            out.append(s)

        kp = np.concatenate(out, axis=1) if len(out) > 1 else out[0]

        if self.training and self.temporal_dropout > 0:
            n_drop = int(math.floor(self.temporal_dropout * self.frames))
            if n_drop > 0:
                dropped = np.random.choice(self.frames, size=n_drop, replace=False)
                kp[dropped] = 0.0

        return torch.from_numpy(np.ascontiguousarray(kp)).float(), int(sample["label"])


# --------------------------------------------------------------------------
# Model.  --variant full reproduces the published architecture exactly.
# The other variants exist only for the controlled ablations the Editor asked
# for and are never used for the main re-evaluation runs.
# --------------------------------------------------------------------------
class CDFormer(nn.Module):
    def __init__(
        self,
        seq_len,
        num_joints=25,
        num_classes=120,
        d_model=192,
        heads=8,
        layers=12,
        dropout=0.15,
        d_ff=2048,
        variant="full",
    ):
        super().__init__()
        self.variant = variant
        self.use_temb = variant not in ("no_temb", "vanilla")
        self.use_jemb = variant not in ("no_jemb", "vanilla")
        self.pool = {"cls_only": "cls", "avg_only": "avg"}.get(variant, "both")
        if variant == "vanilla":
            self.pool = "cls"

        self.proj = nn.Linear(3, d_model)
        if self.use_temb:
            self.temb = nn.Embedding(seq_len, d_model)
        if self.use_jemb:
            self.jemb = nn.Embedding(num_joints, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.enc = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model))
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        b, t, j, _ = x.shape
        x = self.proj(x)
        if self.use_temb:
            t_ids = torch.arange(t, device=x.device)
            x = x + self.temb(t_ids).unsqueeze(1)
        if self.use_jemb:
            j_ids = torch.arange(j, device=x.device) % self.jemb.num_embeddings
            x = x + self.jemb(j_ids)
        x = self.norm(self.drop(x.reshape(b, t * j, -1)))
        x = torch.cat([self.cls.expand(b, -1, -1), x], dim=1)
        x = self.enc(x)
        if self.pool == "cls":
            h = x[:, 0]
        elif self.pool == "avg":
            h = x[:, 1:].mean(dim=1)
        else:
            h = x[:, 0] + x[:, 1:].mean(dim=1)
        return self.head(h)


# --------------------------------------------------------------------------
# Splits.
# --------------------------------------------------------------------------
def parse_frame_dir(frame_dir):
    """NTU file names look like S001C001P001R001A001."""
    return {
        "setup": int(frame_dir[1:4]),
        "camera": int(frame_dir[5:8]),
        "subject": int(frame_dir[9:12]),
        "action": int(frame_dir[17:20]),
    }


def resolve_protocol_indices(data, protocol):
    train_key = f"{protocol}_train"
    eval_key = f"{protocol}_val"
    split = data.get("split", {})
    annotations = data.get("annotations", [])

    if train_key not in split or eval_key not in split:
        raise KeyError(f"Missing {train_key!r} or {eval_key!r} in annotation file")

    id_to_index = {}
    for idx, sample in enumerate(annotations):
        frame_dir = sample.get("frame_dir")
        if frame_dir is None:
            raise ValueError(f"Annotation {idx} has no frame_dir")
        if frame_dir in id_to_index:
            raise ValueError(f"Duplicate frame_dir: {frame_dir}")
        id_to_index[frame_dir] = idx

    def map_ids(ids, key):
        missing = [name for name in ids if name not in id_to_index]
        if missing:
            raise ValueError(f"{key} contains missing IDs, first: {missing[:3]}")
        return [id_to_index[name] for name in ids]

    train_idx = map_ids(split[train_key], train_key)
    eval_idx = map_ids(split[eval_key], eval_key)

    if set(train_idx) & set(eval_idx):
        raise ValueError(f"{protocol.upper()} train/evaluation partitions overlap")

    return train_idx, eval_idx, train_key, eval_key


def carve_validation(annotations, train_idx, group_key, held_out_groups, split_seed):
    """Split the official TRAINING partition by subject or by setup.

    Grouping matters: a random split by clip would put the same subject on both
    sides and the validation subset would no longer be independent.  The key is
    chosen per dataset and protocol in DATASET_PROTOCOLS; NTU-60 X-View groups
    by subject because its training partition has only two camera groups.
    """
    group_of = {
        i: parse_frame_dir(annotations[i]["frame_dir"])[group_key] for i in train_idx
    }
    groups = sorted(set(group_of.values()))
    if held_out_groups >= len(groups):
        raise ValueError(
            f"Cannot hold out {held_out_groups} of {len(groups)} {group_key}s"
        )

    # A dedicated seed, independent of the training seed, so that every run
    # shares one validation split and the seeds stay comparable.
    rng = random.Random(split_seed)
    held = sorted(rng.sample(groups, held_out_groups))
    held_set = set(held)

    optim_idx = [i for i in train_idx if group_of[i] not in held_set]
    val_idx = [i for i in train_idx if group_of[i] in held_set]
    if not val_idx or not optim_idx:
        raise ValueError("Validation carve produced an empty split")
    return optim_idx, val_idx, group_key, groups, held


# --------------------------------------------------------------------------
# Train / evaluate.
# --------------------------------------------------------------------------
def load_model_checkpoint(model, path, device, args=None):
    raw = torch.load(path, map_location=device, weights_only=False)
    # Guard against cross-run initialisation (e.g. an X-Set stage 2 started from an
    # X-Sub stage-1 checkpoint, whose training set contains X-Set test clips).
    if args is not None:
        cfg = raw.get("config") if isinstance(raw, dict) else None
        if cfg is None:
            if not args.allow_foreign_init:
                raise RuntimeError(
                    f"{path} carries no training config, so it cannot be checked against this "
                    "run. Use a stage-1 checkpoint written by this script, or pass "
                    "--allow-foreign-init if you are sure it was trained on this split.")
        else:
            keys = ("dataset", "protocol", "frames", "seed", "split_seed", "val_groups")
            bad = {k: (cfg.get(k), getattr(args, k, None)) for k in keys
                   if cfg.get(k) != getattr(args, k, None)}
            if bad:
                raise RuntimeError(
                    f"Initialisation checkpoint {path} was trained with a different "
                    f"run setting {bad} (checkpoint, this run). Stage 2 must start from the "
                    "stage-1 checkpoint of the same dataset, protocol, frames, seed and split.")
    if isinstance(raw, dict) and "model" in raw:
        state = raw["model"]
    elif isinstance(raw, dict) and "state_dict" in raw:
        state = raw["state_dict"]
    else:
        state = raw
    state = {k.removeprefix("module."): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint does not match the requested architecture. "
            f"Missing={missing[:5]}, unexpected={unexpected[:5]}"
        )


def reset_classification_head(model):
    nn.init.xavier_uniform_(model.head.weight)
    if model.head.bias is not None:
        nn.init.zeros_(model.head.bias)


def set_encoder_frozen(model, n_layers, frozen):
    n_layers = min(max(int(n_layers), 0), len(model.enc.layers))
    for layer in model.enc.layers[:n_layers]:
        for parameter in layer.parameters():
            parameter.requires_grad = not frozen


@torch.no_grad()
def evaluate(model, loader, device, criterion, desc="EVAL", return_predictions=False):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    preds, trues = [], []

    for x, y in tqdm(loader, desc=desc, leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            logits = model(x)
            loss = criterion(logits, y)
        pred = logits.argmax(dim=1)
        total_loss += loss.item() * y.size(0)
        total_correct += (pred == y).sum().item()
        total += y.size(0)
        if return_predictions:
            preds.append(pred.cpu().numpy())
            trues.append(y.cpu().numpy())

    loss = total_loss / max(total, 1)
    acc = 100.0 * total_correct / max(total, 1)
    if return_predictions:
        return loss, acc, np.concatenate(preds), np.concatenate(trues)
    return loss, acc


def balanced_accuracy(preds, trues, num_classes):
    """Mean per-class recall.  Reported separately from Top-1, never mixed."""
    recalls = []
    for c in range(num_classes):
        mask = trues == c
        if mask.sum():
            recalls.append(float((preds[mask] == c).mean()))
    return 100.0 * float(np.mean(recalls)) if recalls else 0.0


def train_one_epoch(
    model, loader, device, criterion, optimizer, scaler, accumulation_steps, epoch, epochs
):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    running_correct = 0
    seen = 0

    bar = tqdm(loader, desc=f"TRAIN {epoch:03d}/{epochs:03d}", leave=False)
    for step, (x, y) in enumerate(bar, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"
        ):
            logits = model(x)
            raw_loss = criterion(logits, y)
            loss = raw_loss / accumulation_steps

        scaler.scale(loss).backward()
        if step % accumulation_steps == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        batch = y.size(0)
        running_loss += raw_loss.item() * batch
        running_correct += (logits.argmax(dim=1) == y).sum().item()
        seen += batch
        bar.set_postfix(
            loss=f"{running_loss / max(seen,1):.4f}",
            acc=f"{100.0 * running_correct / max(seen,1):.2f}%",
        )

    return running_loss / max(seen, 1), 100.0 * running_correct / max(seen, 1)


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_val, args):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": int(epoch),
            "best_validation_accuracy": float(best_val),
            "config": vars(args),
        },
        path,
    )


def main(args):
    seed_everything(args.seed)

    if args.reset_head and not args.init_checkpoint:
        raise ValueError("--reset-head requires --init-checkpoint")
    if args.micro_batch < 1 or args.accumulation_steps < 1:
        raise ValueError("batch and accumulation values must be positive")

    device = torch.device(
        "cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    )
    if args.device == "cuda" and device.type != "cuda":
        raise RuntimeError("CUDA requested but no CUDA device is available")

    dataset_spec = DATASET_PROTOCOLS[args.dataset]
    num_classes = dataset_spec["num_classes"]
    protocol_spec = dataset_spec["protocols"][args.protocol]
    group_key = protocol_spec["group_key"]

    with open(args.pkl, "rb") as handle:
        data = pickle.load(handle)

    annotations = data["annotations"]
    train_idx, test_idx, train_key, test_key = resolve_protocol_indices(
        data, args.protocol
    )

    # Guard against the annotation file and --dataset disagreeing.  Evaluating
    # a 60-class dataset with a 120-output head leaves 60 classes with no
    # samples, which keeps Top-1 valid but makes any macro-averaged metric
    # meaningless.  That mismatch produced a spurious ~48% recall in the
    # previous round and must never recur silently.
    labels = [int(annotations[i]["label"]) for i in train_idx + test_idx]
    observed = max(labels) + 1
    if observed > num_classes:
        raise RuntimeError(
            f"Annotation file contains label {max(labels)} but --dataset "
            f"{args.dataset} declares {num_classes} classes. Wrong pkl for this "
            f"dataset."
        )
    if observed < num_classes:
        raise RuntimeError(
            f"Annotation file contains only {observed} distinct class indices "
            f"but --dataset {args.dataset} declares {num_classes}. Wrong pkl, or "
            f"--dataset should be ntu60."
        )

    optim_idx, val_idx, group_key, all_groups, held_groups = carve_validation(
        annotations, train_idx, group_key, args.val_groups, args.split_seed
    )

    num_joints = 50 if args.body_mode == "two" else 25
    complexity = analytical_complexity(
        args.frames, 25, args.d_model, args.heads, args.layers, args.d_ff, num_classes
    )

    print(f"Dataset:             {args.dataset} ({num_classes} classes)")
    print(f"Protocol:            {args.protocol.upper()}   frames={args.frames}   variant={args.variant}")
    print(f"Official training:   {train_key} ({len(train_idx)} samples, {len(all_groups)} {group_key}s)")
    print(f"  -> optimisation:   {len(optim_idx)} samples ({len(all_groups) - len(held_groups)} {group_key}s)")
    print(f"  -> validation:     {len(val_idx)} samples ({len(held_groups)} {group_key}s) {group_key}s={held_groups}")
    print(f"Official evaluation: {test_key} ({len(test_idx)} samples) -- scored ONCE at the end")
    print(f"Complexity:          {complexity['gflops']:.4f} GFLOPs ({complexity['gmacs']:.4f} GMACs, {complexity['tokens']} tokens)")
    print(f"Seeds:               training seed={args.seed}, split seed={args.split_seed} (shared across runs)")

    loader_common = dict(
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    ds_common = dict(frames=args.frames, sampling=args.sampling, body_mode=args.body_mode)

    train_loader = DataLoader(
        NTUDataset(
            annotations, optim_idx, training=True,
            temporal_dropout=args.temporal_dropout,
            temporal_jitter=args.temporal_jitter, **ds_common,
        ),
        batch_size=args.micro_batch, shuffle=True, drop_last=False, **loader_common,
    )
    val_loader = DataLoader(
        NTUDataset(annotations, val_idx, training=False, **ds_common),
        batch_size=args.eval_batch, shuffle=False, drop_last=False, **loader_common,
    )
    test_loader = DataLoader(
        NTUDataset(annotations, test_idx, training=False, **ds_common),
        batch_size=args.eval_batch, shuffle=False, drop_last=False, **loader_common,
    )

    model = CDFormer(
        seq_len=args.frames, num_joints=num_joints, num_classes=num_classes,
        d_model=args.d_model, heads=args.heads, layers=args.layers,
        dropout=args.dropout, d_ff=args.d_ff, variant=args.variant,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters:          {n_params:,}")
    if args.variant == "full" and args.body_mode != "two":
        expected = EXPECTED_PARAMS.get(num_classes, {}).get(args.frames)
        if expected and n_params != expected:
            raise RuntimeError(
                f"Parameter count {n_params:,} does not match the published "
                f"architecture ({expected:,}) for {args.dataset} at "
                f"{args.frames} frames."
            )
        print("                     matches the published architecture")

    if args.init_checkpoint:
        load_model_checkpoint(model, args.init_checkpoint, device, args)
        print(f"Loaded initialisation checkpoint: {args.init_checkpoint}")
    if args.reset_head:
        reset_classification_head(model)
        set_encoder_frozen(model, args.freeze_layers, frozen=True)
        print(f"Head reset; first {args.freeze_layers} layers frozen for {args.unfreeze_epoch} epochs.")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.min_lr
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "config.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "dataset": args.dataset,
                "num_classes": num_classes,
                "complexity": complexity,
                "parameters": n_params,
                "split": {
                    "group_key": group_key,
                    "all_training_groups": all_groups,
                    "held_out_for_validation": held_groups,
                    "optimisation_samples": len(optim_idx),
                    "validation_samples": len(val_idx),
                    "official_evaluation_samples": len(test_idx),
                },
                "run_independence": {
                    "parameters_independently_initialised": True,
                    "seed_controls": [
                        "weight initialisation", "data-order shuffling", "dropout",
                        "temporal token dropout", "temporal jitter",
                    ],
                    "checkpoints_shared_between_runs": bool(args.init_checkpoint),
                },
            },
            indent=2, default=str,
        ),
        encoding="utf-8",
    )

    best_val = -1.0
    best_epoch = -1
    stale = 0
    history = []
    val_curve = []

    for epoch in range(1, args.epochs + 1):
        if args.reset_head and args.freeze_layers > 0 and epoch == args.unfreeze_epoch + 1:
            set_encoder_frozen(model, args.freeze_layers, frozen=False)
            print(f"Encoder unfrozen before epoch {epoch}.")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, device, criterion, optimizer, scaler,
            args.accumulation_steps, epoch, args.epochs,
        )
        val_loss, val_acc = evaluate(model, val_loader, device, criterion, desc="VAL")
        # Record the learning rate this epoch actually ran with, BEFORE stepping
        # the scheduler.  Reading it after the step logs the next epoch's value
        # and shifts the whole column by one, which makes the logged schedule
        # disagree with the schedule the run followed.
        epoch_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        val_curve.append(val_acc)

        # Selection score.  A short moving average damps the noise of a small
        # validation subset; --select-smooth 1 restores plain best-epoch.
        window = val_curve[-args.select_smooth:]
        score = sum(window) / len(window)

        row = {
            "epoch": epoch,
            "lr": epoch_lr,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "validation_loss": val_loss,
            "validation_accuracy": val_acc,
            "selection_score": score,
        }

        # Optional, ANALYSIS ONLY: scoring the official partition every epoch
        # lets us quantify how much test-set checkpoint selection would have
        # inflated the result.  It never feeds selection or early stopping.
        if args.track_test_for_bias_analysis:
            _, t_acc = evaluate(model, test_loader, device, criterion, desc="TEST(track)")
            row["official_accuracy_tracking_only"] = t_acc

        history.append(row)
        (outdir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(
            f"[{args.protocol.upper()} T{args.frames} s{args.seed}] E{epoch:03d} "
            f"train={train_acc:.2f}% val={val_acc:.2f}% score={score:.2f}% "
            f"lr={optimizer.param_groups[0]['lr']:.6g}"
        )

        save_checkpoint(outdir / "last_model.pth", model, optimizer, scheduler, epoch, best_val, args)
        if score > best_val:
            best_val, best_epoch, stale = score, epoch, 0
            save_checkpoint(outdir / "best_model.pth", model, optimizer, scheduler, epoch, best_val, args)
            print(f"New best validation score: {best_val:.2f}% (epoch {epoch})")
        else:
            stale += 1

        if stale >= args.patience:
            print(f"Early stopping after {stale} epochs without improvement.")
            break

    # ---------------------------------------------------------------- final
    # The official partition is scored here, once, with the checkpoint that
    # the validation subset selected.
    print(f"\nSelected epoch {best_epoch} (validation score {best_val:.2f}%).")
    load_model_checkpoint(model, outdir / "best_model.pth", device)
    test_loss, test_acc, preds, trues = evaluate(
        model, test_loader, device, criterion, desc="OFFICIAL", return_predictions=True
    )
    bal_acc = balanced_accuracy(preds, trues, num_classes)

    np.savez_compressed(
        outdir / "predictions.npz",
        sample_ids=np.array([annotations[i]["frame_dir"] for i in test_idx]),
        true_label=trues,
        predicted_label=preds,
    )
    results = {
        "dataset": args.dataset,
        "num_classes": num_classes,
        "protocol": args.protocol,
        "frames": args.frames,
        "variant": args.variant,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "selected_epoch": best_epoch,
        "validation_score_at_selection": best_val,
        "validation_accuracy_at_selection": val_curve[best_epoch - 1],
        "official_top1": test_acc,
        "official_balanced_accuracy": bal_acc,
        "official_loss": test_loss,
        "parameters": n_params,
        "gflops": complexity["gflops"],
        "gmacs": complexity["gmacs"],
        "selection": "checkpoint chosen on a validation subset held out of the "
                     "official training partition; official partition scored once",
    }
    if args.track_test_for_bias_analysis:
        tracked = [r["official_accuracy_tracking_only"] for r in history]
        results["selection_bias_analysis"] = {
            "best_official_over_epochs": max(tracked),
            "official_at_final_epoch": tracked[-1],
            "official_at_selected_epoch": tracked[best_epoch - 1],
            "inflation_if_selected_on_official": max(tracked) - test_acc,
        }
    (outdir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"Official Top-1:             {test_acc:.2f}%")
    print(f"Official balanced accuracy: {bal_acc:.2f}%")
    if args.track_test_for_bias_analysis:
        b = results["selection_bias_analysis"]
        print(f"Selection bias avoided:     {b['inflation_if_selected_on_official']:.2f} points")
    print(f"Outputs: {outdir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Train CD-Former with an independent validation subset."
    )
    p.add_argument("--pkl", required=True,
                   help="PySKL annotation file: ntu120_3danno.pkl or ntu60_3danno.pkl")
    p.add_argument("--dataset", choices=["ntu120", "ntu60"], default="ntu120")
    p.add_argument("--protocol", choices=["xsub", "xset", "xview"], required=True,
                   help="ntu120: xsub, xset. ntu60: xsub, xview. "
                        "NTU RGB+D 60 has no X-Set.")
    p.add_argument("--frames", type=int, choices=[16, 24, 32], default=32)
    p.add_argument("--outdir", required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42, help="training seed; vary across runs")

    # Validation carve
    p.add_argument("--val-groups", type=int, default=0,
                   help="groups held out for validation; 0 picks the per-protocol "
                        "default (ntu120 xsub 6, xset 3; ntu60 xsub 3, xview 4)")
    p.add_argument("--split-seed", type=int, default=2027,
                   help="seed for the carve; keep IDENTICAL across all runs")
    p.add_argument("--select-smooth", type=int, default=3,
                   help="epochs in the moving average used for selection; 1 = plain best epoch")
    p.add_argument("--track-test-for-bias-analysis", action="store_true",
                   help="score the official partition each epoch for ANALYSIS ONLY; "
                        "never used for selection or early stopping")

    # Architecture -- defaults reproduce the published model exactly
    p.add_argument("--d-model", dest="d_model", type=int, default=192)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--d-ff", dest="d_ff", type=int, default=2048)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--variant",
                   choices=["full", "no_temb", "no_jemb", "cls_only", "avg_only", "vanilla"],
                   default="full", help="ablations only; 'full' is the published model")

    # Preprocessing comparisons requested by Reviewers 1, 2 and 5
    p.add_argument("--sampling", choices=["center", "uniform"], default="center")
    p.add_argument("--body-mode", choices=["first", "max_motion", "two"], default="first")

    # Optimisation -- unchanged
    p.add_argument("--lr", type=float, default=8e-3)
    p.add_argument("--min-lr", type=float, default=0.0)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--temporal-dropout", type=float, default=0.2)
    p.add_argument("--temporal-jitter", type=int, default=6)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--micro-batch", type=int, default=20)
    p.add_argument("--accumulation-steps", type=int, default=20)
    p.add_argument("--eval-batch", type=int, default=32)

    p.add_argument("--allow-foreign-init", dest="allow_foreign_init", action="store_true",

        help="allow an --init-checkpoint without a stored training config (not recommended)")

    p.add_argument("--init-checkpoint", default="")
    p.add_argument("--reset-head", action="store_true")
    p.add_argument("--freeze-layers", type=int, default=12)
    p.add_argument("--unfreeze-epoch", type=int, default=15)

    a = p.parse_args()

    available = DATASET_PROTOCOLS[a.dataset]["protocols"]
    if a.protocol not in available:
        raise SystemExit(
            f"--protocol {a.protocol} is not defined for {a.dataset}. "
            f"Available: {', '.join(sorted(available))}."
        )
    if a.val_groups == 0:
        a.val_groups = available[a.protocol]["default_val_groups"]
    if a.select_smooth < 1:
        raise SystemExit("--select-smooth must be at least 1")
    main(a)
