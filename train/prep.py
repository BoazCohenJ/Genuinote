"""Build the Genuinote training set: 10 s mono 32 kHz clips from AI-generated and human music.

Everything is streamed from Hugging Face (no full-dataset downloads). Clips are stored as raw int16
in <out>/<split>.i16 with one CSV row per clip in <out>/<split>.csv. Re-running resumes.

Sources (label 1 = AI, 0 = human):
  suno_v3   humair025/suno-audio           MIT       Suno chirp-v3 era (2024)
  suno_v55  webshart/suno-various-94k      see card  Suno v5.5 "chirp-fenix" (2026)
  udio      blanchon/udio_dataset          CC0       Udio
  acestep   webshart covers (ACE-Step 1.5) see card  test only: a generator never seen in training
  jamendo   rkstgr/mtg-jamendo             CC (Jamendo artists)
  fma       philgzl/fma-medium             CC (Free Music Archive)

Usage: python prep.py --out /content/data [--scale 1.0] [--workers N]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import deque
from multiprocessing import Pool

import numpy as np
import requests

SR_IN, SR = 44100, 32000
CLIP = SR * 10
CROP_IN = int(SR_IN * 10.6)  # a little longer, trimmed after the codec round trip
LEAD = SR // 4  # skip 0.25 s at the start after decoding (encoder delay)
HF = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"
API = "https://huggingface.co/api/datasets/{repo}/tree/main/{path}"
TOKEN = os.environ.get("HF_TOKEN")
HEAD = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}
FIELDS = ["id", "source", "label", "group", "model", "split", "crop", "aug"]

TARGETS = {  # tracks per source at --scale 1
    "suno_v3": 6000, "suno_v55": 7000, "udio": 6000, "acestep": 800,
    "jamendo": 12000, "fma": 14000,
}
LABEL = {"suno_v3": 1, "suno_v55": 1, "udio": 1, "acestep": 1, "jamendo": 0, "fma": 0}


# ---------------------------------------------------------------- helpers

def get(url, stream=False, headers=None, tries=6, timeout=120):
    for i in range(tries):
        try:
            r = requests.get(url, headers={**HEAD, **(headers or {})}, stream=stream, timeout=timeout)
            if r.status_code in (200, 206):
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(5 * (i + 1))
                continue
            r.raise_for_status()
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))
    raise RuntimeError(f"giving up on {url}")


def ls(repo, path):
    out, url = [], API.format(repo=repo, path=path)
    while url:
        r = get(url)
        out += r.json()
        url = r.links.get("next", {}).get("url")
    return out


def split_of(source, group):
    if source == "acestep":
        return "test"
    h = int(hashlib.sha1(f"{source}:{group}".encode()).hexdigest(), 16) % 100
    return "train" if h < 85 else "val" if h < 90 else "test"


def iter_tar(resp):
    """Yield {stem: {ext: bytes}} groups from a streamed tar (members of one sample are adjacent)."""
    cur, stem = {}, None
    with tarfile.open(fileobj=resp.raw, mode="r|") as t:
        for m in t:
            if not m.isfile():
                continue
            s, _, ext = m.name.rpartition(".")
            if s != stem and cur:
                yield stem, cur
                cur = {}
            stem = s
            cur[ext.lower()] = t.extractfile(m).read()
    if cur:
        yield stem, cur


# ---------------------------------------------------------------- sources (run in the main process)

def src_suno_v3(rng):
    repo = "humair025/suno-audio"
    files = [f["path"] for d in ls(repo, "") if d["type"] == "directory"
             for f in ls(repo, d["path"]) if f["path"].endswith(".arrow")]
    rng.shuffle(files)
    import pyarrow as pa
    for path in files:
        try:
            r = get(HF.format(repo=repo, path=path), stream=True)
            for batch in pa.ipc.open_stream(r.raw):
                t = batch.to_pydict()
                for i in range(batch.num_rows):
                    a = t["audio"][i] or {}
                    if a.get("bytes"):
                        yield dict(id=t["id"][i], group=t["handle"][i] or t["id"][i],
                                   model=t["model_name"][i] or "", data=a["bytes"])
        except Exception as e:  # noqa: BLE001
            print(f"[suno_v3] {path}: {e}", flush=True)


def _indexed(repo, folder, rng, per_shard):
    """Range-fetch individual mp3s from tar shards that ship a JSON offset index."""
    idx = [f["path"] for f in ls(repo, folder) if f["path"].endswith(".json")]
    rng.shuffle(idx)
    for jpath in idx:
        try:
            meta = get(HF.format(repo=repo, path=jpath)).json()
            tar = f"{folder}/{meta['path']}"
            ents = [e for e in meta["files"].values() if e["path"].endswith(".mp3")]
            rng.shuffle(ents)
            for e in ents[:per_shard]:
                yield dict(url=HF.format(repo=repo, path=tar), offset=e["offset"], length=e["length"],
                           id=e["path"][:-4], meta=e.get("json_metadata") or {})
        except Exception as e:  # noqa: BLE001
            print(f"[{folder}] {jpath}: {e}", flush=True)


def src_suno_v55(rng):
    for e in _indexed("webshart/suno-various-94k", "original", rng, per_shard=90):
        m = e.pop("meta")
        yield dict(e, group=m.get("creator") or e["id"], model=m.get("model_name", ""))


def src_acestep(rng):
    for e in _indexed("webshart/suno-various-94k", "covers", rng, per_shard=10):
        e.pop("meta")
        yield dict(e, group=e["id"], model="ace-step-1.5")


def src_udio(rng):
    repo = "blanchon/udio_dataset"
    files = [f["path"] for f in ls(repo, "data") if f["path"].endswith(".tar")]
    rng.shuffle(files)
    for path in files:
        try:
            for stem, parts in iter_tar(get(HF.format(repo=repo, path=path), stream=True)):
                if "mp3" in parts:
                    j = json.loads(parts.get("json", b"{}") or b"{}")
                    tid = j.get("id") or f"{path}:{stem}"
                    yield dict(id=tid, group=tid, model="udio", data=parts["mp3"])
        except Exception as e:  # noqa: BLE001
            print(f"[udio] {path}: {e}", flush=True)


def src_jamendo(rng):
    repo = "rkstgr/mtg-jamendo"
    local = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jamendo_artists.tsv")
    tsv = open(local, encoding="utf-8").read() if os.path.exists(local) else ""
    for url in ([] if tsv.startswith("TRACK_ID") else ("https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/raw_30s_cleantags.tsv",
                "https://cdn.jsdelivr.net/gh/MTG/mtg-jamendo-dataset@master/data/raw_30s_cleantags.tsv",
                "https://github.com/MTG/mtg-jamendo-dataset/raw/master/data/raw_30s_cleantags.tsv")):
        try:
            tsv = requests.get(url, timeout=60).text
            if tsv.startswith("TRACK_ID"):
                break
        except requests.RequestException:
            pass
    if not tsv.startswith("TRACK_ID"):
        print("[jamendo] artist list unavailable; grouping by track", flush=True)
        tsv = ""
    artist = {}
    for line in tsv.splitlines()[1:]:
        p = line.split("\t")
        if len(p) > 1 and p[0].startswith("track_"):
            artist[int(p[0][6:])] = p[1]
    files = [f["path"] for sub in ("data/train", "data/val") for f in ls(repo, sub) if f["path"].endswith(".tar")]
    rng.shuffle(files)
    for path in files:
        try:
            for stem, parts in iter_tar(get(HF.format(repo=repo, path=path), stream=True)):
                ext = next((k for k in ("opus", "mp3", "ogg") if k in parts), None)
                if ext:
                    tid = stem.rsplit("/", 1)[-1]
                    g = artist.get(int(tid), tid) if tid.isdigit() else tid
                    yield dict(id=f"jam{tid}", group=g, model="human", data=parts[ext])
        except Exception as e:  # noqa: BLE001
            print(f"[jamendo] {path}: {e}", flush=True)


def src_fma(rng):
    repo = "philgzl/fma-medium"
    files = [f["path"] for f in ls(repo, "data") if f["path"].endswith(".parquet")]
    rng.shuffle(files)
    import pyarrow.parquet as pq
    for path in files:
        try:
            tab = pq.read_table(io.BytesIO(get(HF.format(repo=repo, path=path)).content)).to_pydict()
            for a, name in zip(tab["audio"], tab["name"]):
                data = a.get("bytes") if isinstance(a, dict) else a
                if data:
                    tid = str(name).rsplit("/", 1)[-1].split(".")[0]
                    yield dict(id=f"fma{tid}", group=tid, model="human", data=data)
        except Exception as e:  # noqa: BLE001
            print(f"[fma] {path}: {e}", flush=True)


SOURCES = {"suno_v3": src_suno_v3, "suno_v55": src_suno_v55, "udio": src_udio,
           "acestep": src_acestep, "jamendo": src_jamendo, "fma": src_fma}


# ---------------------------------------------------------------- audio work (worker processes)

def ff(args, data):
    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", *args], input=data, capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.decode(errors="replace")[:200])
    return p.stdout


PCM_IN = ["-f", "s16le", "-ar", str(SR_IN), "-ac", "1", "-i", "pipe:0"]
CODECS = {
    "mp3": (["-c:a", "libmp3lame", "-f", "mp3"], [96, 128, 160, 192, 256, 320]),
    "opus": (["-c:a", "libopus", "-f", "ogg"], [64, 96, 128, 160]),
    "aac": (["-c:a", "aac", "-f", "adts"], [96, 128, 192, 256]),
}


def pick_aug(rng):
    r = rng.random()
    if r < 0.35:
        return "none"
    name = "mp3" if r < 0.70 else "opus" if r < 0.85 else "aac"
    return f"{name}{rng.choice(CODECS[name][1])}"


SHM = "/dev/shm" if os.path.isdir("/dev/shm") else None
CROP_IN_S = CROP_IN / SR_IN


def probe_seconds(path):
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    try:
        return float(p.stdout.strip())
    except ValueError:
        return None


def clip_from_file(path, start_s, aug):
    """Decode only the window we need (input seeking), optionally through a lossy codec, to 32 kHz mono."""
    win = ["-ss", f"{start_s:.3f}", "-t", f"{CROP_IN_S:.3f}", "-i", path]
    if aug == "none":
        out = ff([*win, "-f", "s16le", "-ac", "1", "-ar", str(SR), "pipe:1"], None)
    else:
        name = next(c for c in CODECS if aug.startswith(c))
        args, _ = CODECS[name]
        rate = "48000" if name == "opus" else str(SR_IN)
        enc = ff([*win, "-ac", "1", "-ar", rate, *args[:2], "-b:a", f"{aug[len(name):]}k", *args[2:],
                  "pipe:1"], None)
        out = ff(["-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(SR), "pipe:1"], enc)
    x = np.frombuffer(out, dtype=np.int16)
    if len(x) < LEAD + CLIP:
        raise RuntimeError("short after decode")
    x = x[LEAD:LEAD + CLIP]
    if np.sqrt(np.mean(x.astype(np.float32) ** 2)) < 150:
        return None  # (near) silent
    return x


def plan(item, dur):
    """Crop start times (s) and codec choices. Train: 2 random crops; val/test: the app's 4 positions."""
    rng = random.Random(item["id"])
    if item["split"] == "train":
        lo, hi = 0.05 * dur, 0.95 * dur - CROP_IN_S
        starts = [rng.uniform(lo, max(lo, hi)) for _ in range(2)]
        return starts, [pick_aug(rng) for _ in starts]
    lo, hi = 0.10 * dur, max(0.10 * dur, 0.90 * dur - CROP_IN_S)
    return [lo + (hi - lo) * k / 3 for k in range(4)], ["none"] * 4


def work(item):
    tmp = None
    try:
        if "url" in item:
            a, b = item["offset"], item["offset"] + item["length"] - 1
            item["data"] = get(item["url"], headers={"Range": f"bytes={a}-{b}"}).content
        fd, tmp = tempfile.mkstemp(suffix=".audio", dir=SHM)
        with os.fdopen(fd, "wb") as f:
            f.write(item.pop("data"))
        dur = probe_seconds(tmp)
        if dur is None:  # no duration in the container: decode it all once to measure
            dur = len(ff(["-i", tmp, "-f", "s16le", "-ac", "1", "-ar", "8000", "pipe:1"], None)) / 16000
        if dur < 15:
            return None
        clips = []
        for k, (s, aug) in enumerate(zip(*plan(item, dur))):
            x = clip_from_file(tmp, s, aug)
            if x is not None:
                clips.append((k, aug, x))
        return item, clips
    except Exception as e:  # noqa: BLE001
        return {"error": f"{item.get('source')} {item.get('id')}: {e}"}
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)


# ---------------------------------------------------------------- driver

class Writer:
    def __init__(self, out):
        self.out = out
        self.files, self.rows = {}, {}
        os.makedirs(out, exist_ok=True)

    def _open(self, split):
        if split not in self.files:
            raw, meta = f"{self.out}/{split}.i16", f"{self.out}/{split}.csv"
            nrows = 0
            if os.path.exists(meta):
                with open(meta, newline="", encoding="utf-8") as f:
                    nrows = sum(1 for _ in csv.DictReader(f))
            if os.path.exists(raw):  # drop a partly written tail
                with open(raw, "r+b") as f:
                    f.truncate(nrows * CLIP * 2)
            new = not os.path.exists(meta)
            mf = open(meta, "a", newline="", encoding="utf-8")
            w = csv.DictWriter(mf, FIELDS)
            if new:
                w.writeheader()
            self.files[split] = (open(raw, "ab"), mf, w)
        return self.files[split]

    def add(self, item, clips):
        raw, mf, w = self._open(item["split"])
        for k, aug, x in clips:
            raw.write(x.astype("<i2").tobytes())
        raw.flush()
        for k, aug, x in clips:
            w.writerow(dict(id=item["id"], source=item["source"], label=LABEL[item["source"]],
                            group=item["group"], model=item.get("model", ""), split=item["split"],
                            crop=k, aug=aug))
        mf.flush()

    def close(self):
        for raw, mf, _ in self.files.values():
            raw.close()
            mf.close()


def done_ids(out):
    seen = {}
    for split in ("train", "val", "test"):
        p = f"{out}/{split}.csv"
        if os.path.exists(p):
            with open(p, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    seen.setdefault(r["source"], set()).add(r["id"])
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--only", nargs="*", default=list(SOURCES))
    args = ap.parse_args()

    seen = done_ids(args.out)
    writer = Writer(args.out)
    pool = Pool(args.workers)
    for name in args.only:
        target = max(4, int(TARGETS[name] * args.scale))
        have = len(seen.get(name, ()))
        if have >= target:
            print(f"[{name}] already {have}/{target}", flush=True)
            continue
        rng = random.Random(f"genuinote:{name}")
        skip = seen.get(name, set())

        def items():
            for it in SOURCES[name](rng):
                if it["id"] in skip:
                    continue
                it["source"] = name
                it["split"] = split_of(name, str(it["group"]))
                yield it

        t0, errs = time.time(), 0
        pending = deque()

        def handle(res):
            nonlocal have, errs
            if res is None or have >= target:
                return
            if "error" in res:
                errs += 1
                if errs <= 20:
                    print("  skip", res["error"], flush=True)
                return
            item, clips = res
            if clips:
                writer.add(item, clips)
                have += 1
                if have % 200 == 0:
                    print(f"[{name}] {have}/{target}  {time.time() - t0:.0f}s  errors={errs}", flush=True)

        for it in items():  # bounded in-flight queue, so streamed audio doesn't pile up in RAM
            pending.append(pool.apply_async(work, (it,)))
            while len(pending) >= args.workers * 3:
                handle(pending.popleft().get())
            if have >= target:
                break
        while pending and have < target:
            handle(pending.popleft().get())
        print(f"[{name}] done {have} tracks in {time.time() - t0:.0f}s (errors {errs})", flush=True)
        pool.terminate()  # drop anything still queued for this source
        pool = Pool(args.workers)
    pool.terminate()
    writer.close()
    print("PREP_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
