"""Train Genuinote on clips made by prep.py, pick the best epoch on song-level validation, test it.

Usage: python train.py --data /content/data --out /content/run [--epochs 12]
Writes <out>/best.pt, <out>/history.json, <out>/report.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from model import CLIP, Genuinote, random_eq


def random_lowpass(x, p=0.35, lo=5500.0, hi=15000.0, sr=32000):
    """Band-limit a random share of clips (both classes), like old 22 kHz rips and low-bitrate MP3s."""
    if p <= 0:
        return x
    sel = torch.rand(x.shape[0], device=x.device) < p
    if not sel.any():
        return x
    X = torch.fft.rfft(x[sel].float(), dim=1)
    f = torch.linspace(0, sr / 2, X.shape[1], device=x.device)
    cut = lo + torch.rand(int(sel.sum()), 1, device=x.device) * (hi - lo)
    width = 0.04 * cut
    mask = torch.clamp((cut + width - f[None, :]) / (2 * width), 0, 1)
    y = x.clone()
    y[sel] = torch.fft.irfft(X * mask, n=x.shape[1], dim=1).to(x.dtype)
    return y


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Clips(Dataset):
    def __init__(self, data, split):
        self.rows = read_rows(f"{data}/{split}.csv")
        self.path = f"{data}/{split}.i16"
        n = os.path.getsize(self.path) // (CLIP * 2)
        self.rows = self.rows[:n]
        self.y = np.array([int(r["label"]) for r in self.rows], dtype=np.float32)
        self.mm = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.mm is None:
            self.mm = np.memmap(self.path, dtype="<i2", mode="r", shape=(len(self.rows), CLIP))
        x = torch.from_numpy(self.mm[i].astype(np.float32) / 32768.0)
        return x, self.y[i], i


def balanced_weights(rows):
    """Each class gets half the draws; inside a class, every source gets an equal share."""
    by_src = defaultdict(int)
    for r in rows:
        by_src[(r["label"], r["source"])] += 1
    n_src = defaultdict(int)
    for lab, _ in by_src:
        n_src[lab] += 1
    return [0.5 / n_src[r["label"]] / by_src[(r["label"], r["source"])] for r in rows]


@torch.no_grad()
def predict(model, ds, dev, bs=64, workers=4):
    model.eval()
    out = np.zeros(len(ds), dtype=np.float32)
    dl = DataLoader(ds, batch_size=bs, num_workers=workers, pin_memory=True)
    for x, _, idx in dl:
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            out[idx.numpy()] = model(x.to(dev, non_blocking=True)).float().cpu().numpy()
    return out


def auc(y, s):
    y, s = np.asarray(y), np.asarray(s)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def songs(rows, logits):
    """Average clip logits per track (what the app does)."""
    acc = defaultdict(list)
    meta = {}
    for r, l in zip(rows, logits):
        k = (r["source"], r["id"])
        acc[k].append(float(l))
        meta[k] = r
    keys = list(acc)
    return ([int(meta[k]["label"]) for k in keys], np.array([np.mean(acc[k]) for k in keys]),
            [meta[k]["source"] for k in keys])


def thr_at_fpr(y, s, fpr):
    neg = np.sort(np.asarray(s)[np.asarray(y) == 0])
    if not len(neg):
        return 0.0
    i = min(len(neg) - 1, int(math.ceil((1 - fpr) * len(neg))))
    return float(neg[i])


def summarize(y, s, src, thr):
    y, s = np.asarray(y), np.asarray(s)
    res = {"songs": int(len(y)), "auc": auc(y, s)}
    for name, t in thr.items():
        res[f"tpr@{name}"] = float((s[y == 1] > t).mean()) if (y == 1).any() else None
        res[f"fpr@{name}"] = float((s[y == 0] > t).mean()) if (y == 0).any() else None
    per = {}
    for source in sorted(set(src)):
        m = np.array([x == source for x in src])
        lab = int(y[m][0])
        per[source] = {"songs": int(m.sum()), "label": "ai" if lab else "human"}
        for name, t in thr.items():
            rate = float((s[m] > t).mean())
            per[source][f"flagged@{name}"] = round(rate, 4)
    res["per_source"] = per
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    ap.add_argument("--init", help="start from these weights (fine-tune)")
    ap.add_argument("--lowpass-p", type=float, default=0.0, help="share of clips to band-limit (v0.1.0 used 0; 0.35 raised false positives)")
    ap.add_argument("--limit-steps", type=int, default=0, help="smoke test: stop each epoch early")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    tr, va = Clips(args.data, "train"), Clips(args.data, "val")
    print(f"train clips {len(tr)}  val clips {len(va)}  device {dev}", flush=True)
    sampler = WeightedRandomSampler(balanced_weights(tr.rows), num_samples=len(tr), replacement=True)
    dl = DataLoader(tr, batch_size=args.bs, sampler=sampler, num_workers=args.workers,
                    pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)

    model = Genuinote().to(dev)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=dev))
        print("init from", args.init, flush=True)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = (args.limit_steps or len(dl)) * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)

    best, hist = -1.0, []
    for ep in range(args.epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for step, (x, y, _) in enumerate(dl):
            if args.limit_steps and step >= args.limit_steps:
                break
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            x = x * (torch.randint(0, 2, (x.shape[0], 1), device=dev) * 2 - 1)  # random polarity
            x = random_lowpass(x, args.lowpass_p)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                z = random_eq(model.spec(x))
                loss = F.binary_cross_entropy_with_logits(model.classify(z).float(), y * 0.95 + 0.025)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item(), n + 1
            if step % 200 == 0:
                print(f"  ep{ep} step {step}/{len(dl)} loss {tot / n:.4f}", flush=True)
        vl = predict(model, va, dev, workers=args.workers)
        y, s, src = songs(va.rows, vl)
        thr = {"fpr1": thr_at_fpr(y, s, 0.01)}
        v = summarize(y, s, src, thr)
        score = v["tpr@fpr1"] or 0.0
        hist.append({"epoch": ep, "loss": tot / max(n, 1), "val_auc": v["auc"], "val_tpr@fpr1": score,
                     "secs": round(time.time() - t0)})
        print(json.dumps(hist[-1]), flush=True)
        if score > best:
            best = score
            torch.save(model.state_dict(), f"{args.out}/best.pt")
        json.dump(hist, open(f"{args.out}/history.json", "w"), indent=1)

    # final: thresholds from validation songs, results on the held-out test songs
    model.load_state_dict(torch.load(f"{args.out}/best.pt", map_location=dev))
    y, s, src = songs(va.rows, predict(model, va, dev, workers=args.workers))
    thr = {"likely": thr_at_fpr(y, s, 0.005), "possible": thr_at_fpr(y, s, 0.02)}
    report = {"thresholds_logit": thr, "val": summarize(y, s, src, thr)}
    if os.path.exists(f"{args.data}/test.csv"):
        te = Clips(args.data, "test")
        y, s, src = songs(te.rows, predict(model, te, dev, workers=args.workers))
        report["test"] = summarize(y, s, src, thr)
        np.save(f"{args.out}/test_song_logits.npy", s)
    json.dump(report, open(f"{args.out}/report.json", "w"), indent=1)
    print(json.dumps(report, indent=1), flush=True)
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
