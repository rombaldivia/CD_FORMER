#!/usr/bin/env python3
"""CD-Former training: baseline, head reset and ablations (NTU RGB+D 120 and 60).

Protocol (Scientific Reports revision):
  * Model selection uses a validation subset held out from the official TRAINING
    partition (whole subjects for X-Sub and X-View, whole setups for X-Set).
  * The official test partition is evaluated exactly once, at the end, with the
    checkpoint selected on validation.
  * Every run trains from scratch for its own protocol: stage 2 always starts from
    the stage-1 checkpoint of the SAME run folder, never from another run.

Configurations:
  baseline    one stage from scratch; no label smoothing, no temporal token dropout,
              no temporal jitter, no head reset.
  headreset   stage 1 from scratch with label smoothing 0.1, temporal token dropout
              0.2 and temporal jitter +-6; stage 2: the classification head is
              re-initialised and the encoder is frozen for the first 15 epochs.

Training-recipe comparisons (same two-stage budget as headreset):
  reset_no_freeze      head reset in stage 2, encoder never frozen
  no_reset_no_freeze   stage 2 without head reset or freezing (extended training
                       with the same LR restart: the matched-budget control)
Architectural ablations (same one-stage recipe and budget as baseline):
  notemb / nojemb / noemb   without temporal / joint / both embeddings
  poolcls / poolavg         CLS token only / average of the tokens only (no CLS)

Per epoch the script prints only:  E001  val_acc=81.23
Saved in runs/{dataset}_{config}_{protocol}_t{frames}_s{seed}/:
  stage1_best.pth   best stage-1 checkpoint on validation (two-stage configs)
  best_model.pth    final checkpoint (best on validation)
  predictions.npz   test predictions: sample_ids, targets, predictions
  config.json       settings, split sizes and checkpoint hashes

  python cdformer_train.py --pkl ntu120_3danno.pkl --dataset NTU120 --protocol xsub \
      --frames 32 --config headreset --seed 42 --out runs
"""
import argparse
import hashlib
import json
import math
import pickle
import random
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

TEST_SIZES = {("NTU120", "xsub"): 50919, ("NTU120", "xset"): 59477,
              ("NTU60", "xsub"): 16487, ("NTU60", "xview"): 18932}
# Validation groups held out from the TRAINING partition (never from test).
VAL_GROUPS = {("NTU120", "xsub"): ("subject", [1, 9, 13, 45, 56, 85]),
              ("NTU120", "xset"): ("setup", [8, 16, 30]),
              ("NTU60", "xsub"): ("subject", [4, 5, 27]),
              ("NTU60", "xview"): ("subject", [1, 6, 7, 30])}
ID_RE = re.compile(r"S(\d{3})C(\d{3})P(\d{3})R(\d{3})A(\d{3})")


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def seed_worker(_):
    s = torch.initial_seed() % 2**32
    np.random.seed(s); random.seed(s)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class NTUDataset(Dataset):
    """First skeleton stream, centred fixed window, per-frame normalisation."""

    def __init__(self, ann, idx, frames, training=False, tdrop=0.0, jitter=0):
        self.ann, self.idx, self.T = ann, list(idx), frames
        self.training, self.tdrop, self.jitter = training, tdrop, jitter

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        s = self.ann[self.idx[i]]
        kp = np.asarray(s["keypoint"], dtype=np.float32)
        kp = kp[0] if kp.ndim == 4 else kp
        n = kp.shape[0]
        if n >= self.T:
            st = (n - self.T) // 2
            kp = kp[st:st + self.T]
        else:
            kp = np.concatenate([kp, np.repeat(kp[-1][None], self.T - n, 0)], 0)
        if self.training and self.jitter > 0:
            kp = np.roll(kp, random.randint(-self.jitter, self.jitter), axis=0)
        kp = (kp - kp.mean(1, keepdims=True)) / (kp.std(1, keepdims=True) + 1e-5)
        if self.training and self.tdrop > 0:
            k = int(math.floor(self.tdrop * self.T))
            if k:
                kp[np.random.choice(self.T, k, replace=False)] = 0.0
        return torch.from_numpy(kp), int(s["label"])


class CDFormer(nn.Module):
    def __init__(self, T, J=25, C=120, d=192, heads=8, layers=12, dropout=0.15, d_ff=2048,
                 temb=True, jemb=True, pool="both"):
        super().__init__()
        self.use_temb, self.use_jemb, self.pool = temb, jemb, pool
        self.proj = nn.Linear(3, d)
        self.temb = nn.Embedding(T, d)
        self.jemb = nn.Embedding(J, d)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, heads, d_ff, dropout, activation="relu",
                                           batch_first=True, norm_first=False)
        self.enc = nn.TransformerEncoder(layer, num_layers=layers)
        self.cls = nn.Parameter(torch.randn(1, 1, d))
        self.head = nn.Linear(d, C)

    def forward(self, x):
        b, t, j, _ = x.shape
        x = self.proj(x)
        if self.use_temb:
            x = x + self.temb(torch.arange(t, device=x.device)).unsqueeze(1)
        if self.use_jemb:
            x = x + self.jemb(torch.arange(j, device=x.device))
        x = self.norm(self.drop(x.reshape(b, t * j, -1)))
        if self.pool == "avg":                       # no CLS token at all
            return self.head(self.enc(x).mean(1))
        x = self.enc(torch.cat([self.cls.expand(b, -1, -1), x], 1))
        if self.pool == "cls":
            return self.head(x[:, 0])
        return self.head(x[:, 0] + x[:, 1:].mean(1))


def build_splits(data, dataset, protocol):
    split, ann = data["split"], data["annotations"]
    pos = {s["frame_dir"]: i for i, s in enumerate(ann)}
    tr = [str(x) for x in split[f"{protocol}_train"]]
    te = [str(x) for x in split[f"{protocol}_val"]]          # PySKL calls the test set *_val
    assert not set(tr) & set(te), "official train and test overlap"
    assert len(te) == TEST_SIZES[(dataset, protocol)], f"test size {len(te)} is not official"
    field, groups = VAL_GROUPS[(dataset, protocol)]
    k = {"subject": 3, "setup": 1}[field]
    in_val = lambda i: int(ID_RE.search(i).group(k)) in groups
    val = [i for i in tr if in_val(i)]
    opt = [i for i in tr if not in_val(i)]
    return ([pos[i] for i in opt], [pos[i] for i in val], [pos[i] for i in te],
            dict(train=len(opt), validation=len(val), test=len(te),
                 validation_held_out=f"{field}s {groups} of the training partition"), te)


FULL = dict(label_smoothing=0.1, tdrop=0.2, jitter=6, freeze_epochs=15, two_stage=True,
            head_reset=True, temb=True, jemb=True, pool="both")
BASELINE = dict(FULL, label_smoothing=0.0, tdrop=0.0, jitter=0, freeze_epochs=0,
                two_stage=False, head_reset=False)
CONFIGS = {
    "baseline": dict(BASELINE),
    "headreset": dict(FULL),
    "reset_no_freeze": dict(FULL, freeze_epochs=0),
    "no_reset_no_freeze": dict(FULL, freeze_epochs=0, head_reset=False),
    "notemb": dict(BASELINE, temb=False),
    "nojemb": dict(BASELINE, jemb=False),
    "noemb": dict(BASELINE, temb=False, jemb=False),
    "poolcls": dict(BASELINE, pool="cls"),
    "poolavg": dict(BASELINE, pool="avg"),
}


def components_for(config):
    return dict(CONFIGS[config])


def amp(device):
    return torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    for x, _ in loader:
        with amp(device):
            out.append(model(x.to(device)).argmax(1).cpu())
    return torch.cat(out).numpy()


def run_stage(stage, model, args, comp, loaders, y_val, device, ckpt):
    crit = nn.CrossEntropyLoss(label_smoothing=comp["label_smoothing"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    freeze = stage == 2 and comp["freeze_epochs"] > 0
    if stage == 2 and not freeze:
        for p in model.enc.parameters():
            p.requires_grad = True
    if freeze:
        for p in model.enc.parameters():
            p.requires_grad = False
    best, stale = -1.0, 0
    for ep in range(1, args.epochs + 1):
        if freeze and ep == comp["freeze_epochs"] + 1:
            for p in model.enc.parameters():
                p.requires_grad = True
        model.train(); opt.zero_grad(set_to_none=True)
        loader = loaders["train"]
        for step, (x, y) in enumerate(loader, 1):
            with amp(device):
                loss = crit(model(x.to(device)), y.to(device)) / args.accum
            scaler.scale(loss).backward()
            if step % args.accum == 0 or step == len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        sched.step()
        val_acc = 100.0 * float((predict(model, loaders["val"], device) == y_val).mean())
        print(f"E{ep:03d}  val_acc={val_acc:.2f}", flush=True)
        if val_acc > best:
            best, stale = val_acc, 0
            torch.save({"model": model.state_dict(), "stage": stage, "epoch": ep,
                        "val_acc": val_acc,
                        "run": dict(dataset=args.dataset, protocol=args.protocol,
                                    frames=args.frames, config=args.config, seed=args.seed)},
                       ckpt)
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(torch.load(ckpt, map_location=device)["model"])


def main(a):
    seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    comp = components_for(a.config)
    data = pickle.load(open(a.pkl, "rb"))
    opt_i, val_i, te_i, sizes, te_ids = build_splits(data, a.dataset, a.protocol)
    ann = data["annotations"]
    out = Path(a.out) / f"{a.dataset}_{a.config}_{a.protocol}_t{a.frames}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)

    g = torch.Generator().manual_seed(a.seed)
    kw = dict(num_workers=a.workers, pin_memory=device.type == "cuda", worker_init_fn=seed_worker)
    loaders = dict(
        train=DataLoader(NTUDataset(ann, opt_i, a.frames, True, comp["tdrop"], comp["jitter"]),
                         batch_size=a.batch, shuffle=True, generator=g, **kw),
        val=DataLoader(NTUDataset(ann, val_i, a.frames), batch_size=64, **kw),
        test=DataLoader(NTUDataset(ann, te_i, a.frames), batch_size=64, **kw))
    y_val = np.array([int(ann[i]["label"]) for i in val_i])
    C = 120 if a.dataset == "NTU120" else 60
    model = CDFormer(a.frames, C=C, temb=comp["temb"], jemb=comp["jemb"],
                     pool=comp["pool"]).to(device)

    if comp["two_stage"]:
        run_stage(1, model, a, comp, loaders, y_val, device, out / "stage1_best.pth")
        if comp["head_reset"]:
            nn.init.xavier_uniform_(model.head.weight); nn.init.zeros_(model.head.bias)
            print("STAGE 2: head reset", flush=True)
        else:
            print("STAGE 2: no head reset", flush=True)
        run_stage(2, model, a, comp, loaders, y_val, device, out / "best_model.pth")
    else:
        run_stage(1, model, a, comp, loaders, y_val, device, out / "best_model.pth")

    # official test: evaluated once, with the validation-selected checkpoint
    pred = predict(model, loaders["test"], device)
    y_te = np.array([int(ann[i]["label"]) for i in te_i])
    np.savez_compressed(out / "predictions.npz", sample_ids=np.array(te_ids),
                        targets=y_te, predictions=pred)
    hashes = {p.name: sha256(p) for p in sorted(out.glob("*.pth"))}
    (out / "config.json").write_text(json.dumps(dict(vars(a), components=comp, splits=sizes,
                                                     checkpoint_sha256=hashes), indent=2))
    print(f"TEST  top1={100.0 * float((pred == y_te).mean()):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--dataset", choices=["NTU120", "NTU60"], default="NTU120")
    ap.add_argument("--protocol", choices=["xsub", "xset", "xview"], required=True)
    ap.add_argument("--frames", type=int, choices=[16, 24, 32], default=32)
    ap.add_argument("--config", choices=list(CONFIGS), required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--lr", type=float, default=8e-3)
    ap.add_argument("--weight-decay", dest="weight_decay", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=200, help="maximum epochs per stage")
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--accum", type=int, default=20, help="gradient accumulation (20 x 20 = 400)")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if (a.dataset, a.protocol) not in TEST_SIZES:
        ap.error(f"{a.protocol} is not a protocol of {a.dataset}")
    main(a)
