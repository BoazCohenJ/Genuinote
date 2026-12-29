"""Scan a music library: find audio files, score them with a cache, write reports, playlists and tags."""
from __future__ import annotations

import csv
import html
import json
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

from . import scoring
from .audio import AUDIO_EXTS, load

TAG_SCORE = "GENUINOTE_AI_SCORE"
TAG_VERDICT = "GENUINOTE_VERDICT"


def find_audio(paths: Iterable[str]) -> list[Path]:
    out = []
    for p in paths:
        p = Path(p)
        if p.is_file():
            out.append(p)
        elif p.is_dir():
            for root, _, files in os.walk(p):
                for f in files:
                    if Path(f).suffix.lower() in AUDIO_EXTS and not f.startswith("._"):
                        out.append(Path(root) / f)
    return sorted(set(out))


def cache_path() -> Path:
    base = os.environ.get("LOCALAPPDATA") if sys.platform == "win32" else os.environ.get("XDG_CACHE_HOME")
    base = Path(base) if base else Path.home() / ".cache"
    return base / "genuinote" / "cache.json"


class Cache:
    """Results keyed by absolute path; reused while size, mtime and model version are unchanged."""

    def __init__(self, path: Path | None, model_version: str):
        self.path, self.version = path, model_version
        self.data: dict = {}
        if path and path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self.data = data if isinstance(data, dict) else {}
            except (OSError, ValueError):
                self.data = {}

    @staticmethod
    def _stamp(p: Path) -> list:
        st = p.stat()
        return [st.st_size, int(st.st_mtime)]

    def get(self, p: Path):
        try:
            e = self.data.get(str(p.resolve()))
            if e and e.get("model") == self.version and e.get("stamp") == self._stamp(p):
                return e["result"]
        except (OSError, AttributeError, KeyError):  # file just went away, or a damaged entry
            pass
        return None

    def put(self, p: Path, result: dict):
        try:
            self.data[str(p.resolve())] = {"model": self.version, "stamp": self._stamp(p), "result": result}
        except OSError:  # deleted or moved during the scan
            pass

    def save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data), encoding="utf-8")
        os.replace(tmp, self.path)


def scan(detector, files: list[Path], cache: Cache | None = None, jobs: int = 2,
         progress: Callable[[int, int, dict], None] | None = None) -> list[dict]:
    """Score every file. Decoding runs on `jobs` threads; the model runs on the calling thread."""
    results: list[dict] = [None] * len(files)  # type: ignore[list-item]
    todo = []
    for i, f in enumerate(files):
        hit = cache.get(f) if cache else None
        if hit is not None:
            results[i] = {**hit, "path": str(f), "cached": True}
        else:
            todo.append(i)

    def decode(i):
        try:
            return i, load(str(files[i]), detector.sr), None
        except Exception as e:  # noqa: BLE001 - one bad file must not stop a library scan
            return i, None, f"{type(e).__name__}: {e}"

    done, last_save = len(files) - len(todo), time.monotonic()
    jobs = max(1, jobs)
    try:
        with ThreadPoolExecutor(jobs) as pool:
            # Only a few songs ahead of the model: a decoded song takes about 30 MB, and decoding
            # is usually faster than the model, so a big library would fill the memory.
            waiting, rest = deque(), iter(todo)
            while True:
                while len(waiting) < 2 * jobs and (i := next(rest, None)) is not None:
                    waiting.append(pool.submit(decode, i))
                if not waiting:
                    break
                i, samples, err = waiting.popleft().result()
                if not err:
                    try:
                        r = {"path": str(files[i]), **detector.check_samples(samples)}
                    except Exception as e:  # noqa: BLE001
                        err = f"{type(e).__name__}: {e}"
                if err:
                    r = {"path": str(files[i]), "verdict": "error", "error": err[:300]}
                elif cache:
                    cache.put(files[i], {k: v for k, v in r.items() if k != "path"})
                results[i] = r
                done += 1
                if progress:
                    progress(done, len(files), r)
                if cache and time.monotonic() - last_save > 30:
                    cache.save()
                    last_save = time.monotonic()
    finally:  # also after Ctrl+C, so the next scan goes on from here
        if cache:
            cache.save()
    return results


# ------------------------------------------------------------------ outputs

def summary(results: list[dict]) -> dict:
    out = {v: 0 for v in (*scoring.VERDICTS, "error")}
    for r in results:
        out[r.get("verdict", "error")] = out.get(r.get("verdict", "error"), 0) + 1
    out["total"] = len(results)
    return out


def flagged(results: list[dict], floor: str = scoring.LIKELY_AI) -> list[dict]:
    rs = [r for r in results if scoring.at_least(r.get("verdict", ""), floor)]
    return sorted(rs, key=lambda r: -(r.get("score") or 0))


def write_m3u(results: list[dict], path: str, floor: str = scoring.LIKELY_AI) -> int:
    rs = flagged(results, floor)
    base = Path(path).resolve().parent
    lines = ["#EXTM3U"]
    for r in rs:
        p = Path(r["path"]).resolve()
        try:
            rel = os.path.relpath(p, base)
        except ValueError:  # different drive on Windows
            rel = str(p)
        if "\n" in rel or "\r" in rel:
            continue  # a playlist can't name such a file
        lines.append(f"#EXTINF:-1,{p.stem} (Genuinote {r['score']})")
        lines.append(rel)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", errors="surrogateescape")
    return (len(lines) - 1) // 2


def write_csv(results: list[dict], path: str):
    with open(path, "w", newline="", encoding="utf-8", errors="surrogateescape") as f:
        w = csv.writer(f)
        w.writerow(["path", "verdict", "score", "logit", "duration", "error"])
        for r in sorted(results, key=lambda r: -(r.get("score") if r.get("score") is not None else -1)):
            w.writerow([r["path"], r.get("verdict"), r.get("score"), r.get("logit"), r.get("duration"),
                        r.get("error", "")])


def write_json(results: list[dict], path: str, model_version: str):
    Path(path).write_text(json.dumps({"model": model_version, "summary": summary(results),
                                      "results": results}, indent=1), encoding="utf-8")


LABEL = {scoring.LIKELY_AI: "Likely AI", scoring.POSSIBLE_AI: "Possibly AI",
         scoring.LIKELY_HUMAN: "Likely human", scoring.TOO_SHORT: "Too short", "error": "Error"}


def write_html(results: list[dict], path: str, model_version: str):
    s = summary(results)
    rows = []
    for r in sorted(results, key=lambda r: -(r.get("score") if r.get("score") is not None else -1)):
        v = r.get("verdict", "error")
        sc = "" if r.get("score") is None else r["score"]
        rows.append(f'<tr class="{v}"><td><span class="pill">{LABEL.get(v, v)}</span></td><td class="n">{sc}</td>'
                    f'<td>{html.escape(Path(r["path"]).name)}<div class="dim">{html.escape(str(Path(r["path"]).parent))}'
                    f'</div></td><td class="n">{r.get("duration") or ""}</td></tr>')
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Genuinote report</title>
<style>
:root{{--bg:#fbfaf7;--fg:#1d1b18;--dim:#6b665e;--line:#e4e0d8;--ai:#b3261e;--maybe:#9a6700;--hum:#2d6a4f}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151412;--fg:#ece9e2;--dim:#a39d92;--line:#2e2b27;--ai:#ff8a80;--maybe:#e3b341;--hum:#74c69d}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0;padding:24px 16px;max-width:1100px;margin:auto}}
h1{{font-size:22px;margin:0 0 4px}} .dim{{color:var(--dim);font-size:12px;word-break:break-all}}
.cards{{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0}} .card{{border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:120px}}
.card b{{display:block;font-size:22px}} table{{width:100%;border-collapse:collapse}} td,th{{text-align:left;padding:8px 6px;border-bottom:1px solid var(--line);vertical-align:top}}
.n{{text-align:right;font-variant-numeric:tabular-nums}} .pill{{font-size:12px;font-weight:600;white-space:nowrap}}
.likely_ai .pill{{color:var(--ai)}} .possible_ai .pill{{color:var(--maybe)}} .likely_human .pill{{color:var(--hum)}}
input{{padding:8px;width:100%;max-width:360px;border:1px solid var(--line);border-radius:8px;background:transparent;color:var(--fg)}}
.note{{border-left:3px solid var(--maybe);padding:6px 12px;color:var(--dim);margin:12px 0}}
</style></head><body>
<h1>Genuinote report</h1><div class="dim">{s['total']} files · model {html.escape(model_version)} · {time.strftime('%Y-%m-%d %H:%M')}</div>
<div class="cards"><div class="card"><b>{s[scoring.LIKELY_AI]}</b>Likely AI</div><div class="card"><b>{s[scoring.POSSIBLE_AI]}</b>Possibly AI</div>
<div class="card"><b>{s[scoring.LIKELY_HUMAN]}</b>Likely human</div><div class="card"><b>{s[scoring.TOO_SHORT] + s['error']}</b>Skipped</div></div>
<p class="note">A score is a statistical guess from the sound alone, not proof. It can miss AI songs from generators it hasn't seen, and it can be wrong about human music. Listen and check credits before acting on it.</p>
<input id="q" placeholder="Filter by file name…" oninput="f(this.value)">
<table><thead><tr><th>Verdict</th><th class="n">Score</th><th>File</th><th class="n">Length (s)</th></tr></thead><tbody id="t">
{''.join(rows)}</tbody></table>
<script>function f(q){{q=q.toLowerCase();for(const r of document.getElementById('t').rows)r.style.display=r.textContent.toLowerCase().includes(q)?'':'none'}}</script>
</body></html>"""
    Path(path).write_text(doc, encoding="utf-8", errors="replace")


def write_tags(r: dict) -> bool:
    """Store the score in the file's own tags (needs mutagen). Returns False if the format isn't supported."""
    import mutagen
    from mutagen.id3 import ID3, TXXX
    from mutagen.mp4 import MP4, MP4FreeForm

    if r.get("score") is None:
        return False
    score, v = str(r["score"]), r["verdict"]
    f = mutagen.File(r["path"])
    if f is None:
        return False
    if f.tags is None:
        f.add_tags()
    tags = f.tags
    if isinstance(tags, ID3):
        old = tags.version[1] == 3  # as the file had it, before mutagen's conversion to 2.4
        tags.setall("TXXX:" + TAG_SCORE, [TXXX(encoding=3, desc=TAG_SCORE, text=[score])])
        tags.setall("TXXX:" + TAG_VERDICT, [TXXX(encoding=3, desc=TAG_VERDICT, text=[v])])
        if old:  # keep ID3v2.3: Windows and many car stereos read it better than 2.4
            tags.update_to_v23()
            f.save(v2_version=3)
            return True
    elif isinstance(f, MP4):
        tags["----:com.apple.iTunes:" + TAG_SCORE] = [MP4FreeForm(score.encode())]
        tags["----:com.apple.iTunes:" + TAG_VERDICT] = [MP4FreeForm(v.encode())]
    elif hasattr(tags, "__setitem__") and type(tags).__name__ in ("VCFLACDict", "VComment", "OggVCommentDict",
                                                                   "OggOpusVComment", "APEv2"):
        tags[TAG_SCORE] = score
        tags[TAG_VERDICT] = v
    else:
        return False
    f.save()
    return True
