"""Codec-robustness check: re-encode held-out test clips and see whether verdicts change.

If the model had learned "Opus = human" (Jamendo is stored as Opus), AI songs pushed through Opus
would stop being flagged. Usage: python eval_robust.py --data /content/data --export /content/export
"""
import argparse
import csv
import json
import os
import random
import subprocess
from collections import defaultdict

import numpy as np
import torch

from model import CLIP, SR, Genuinote

CODECS = {
    "none": None,
    "opus96": (["-c:a", "libopus", "-b:a", "96k", "-f", "ogg"], 48000),
    "opus160": (["-c:a", "libopus", "-b:a", "160k", "-f", "ogg"], 48000),
    "mp3_128": (["-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3"], 44100),
    "mp3_320": (["-c:a", "libmp3lame", "-b:a", "320k", "-f", "mp3"], 44100),
    "aac_128": (["-c:a", "aac", "-b:a", "128k", "-f", "adts"], 44100),
    "sr22k": (["-c:a", "pcm_s16le", "-f", "wav"], 22050),
    "mp3_64": (["-c:a", "libmp3lame", "-b:a", "64k", "-f", "mp3"], 44100),
}


def roundtrip(x16, codec):
    if codec is None:
        return x16
    args, rate = codec
    enc = subprocess.run(["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
                          "-ar", str(rate), *args, "pipe:1"], input=x16.tobytes(), capture_output=True).stdout
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(SR),
                          "pipe:1"], input=enc, capture_output=True).stdout
    y = np.frombuffer(out, dtype=np.int16)
    y = np.pad(y, (0, max(0, CLIP - len(y))))[:CLIP]
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--export", required=True)
    ap.add_argument("--per-source", type=int, default=150)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--weights", default=None)
    a = ap.parse_args()
    cfg = json.load(open(f"{a.export}/config.json"))
    thr = cfg["thresholds_logit"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = Genuinote().to(dev).eval()
    m.load_state_dict(torch.load(a.weights or f"{a.export}/model.pt", map_location=dev))

    rows = list(csv.DictReader(open(f"{a.data}/test.csv", newline="", encoding="utf-8")))
    mm = np.memmap(f"{a.data}/test.i16", dtype="<i2", mode="r", shape=(len(rows), CLIP))
    songs = defaultdict(list)
    for i, r in enumerate(rows):
        songs[(r["source"], r["id"])].append(i)
    rng = random.Random(0)
    by_src = defaultdict(list)
    for k in songs:
        by_src[k[0]].append(k)
    pick = []
    for s, ks in by_src.items():
        rng.shuffle(ks)
        pick += ks[: a.per_source]

    out = {}
    for name, codec in CODECS.items():
        if a.only and name not in a.only:
            continue
        res = defaultdict(list)
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(12)
        for key in pick:
            clips = np.stack(list(pool.map(lambda i: roundtrip(np.asarray(mm[i]), codec), songs[key])))
            clips = clips.astype(np.float32) / 32768
            with torch.no_grad():
                lg = m(torch.from_numpy(clips).to(dev)).float().mean().item()
            res[key[0]].append(lg)
        out[name] = {s: {"likely": round(float(np.mean(np.array(v) > thr["likely"])), 4),
                         "possible": round(float(np.mean(np.array(v) > thr["possible"])), 4)}
                     for s, v in res.items()}
        print(name, json.dumps(out[name]), flush=True)
    tag = "" if not a.weights else "_" + os.path.basename(os.path.dirname(a.weights))
    json.dump(out, open(f"{a.export}/robustness{tag}.json", "w"), indent=1)
    print("ROBUST_DONE")


if __name__ == "__main__":
    main()
