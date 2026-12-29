"""genuinote command line."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, scoring

LABEL = {scoring.LIKELY_AI: "LIKELY AI", scoring.POSSIBLE_AI: "possible AI", scoring.LIKELY_HUMAN: "likely human",
         scoring.TOO_SHORT: "too short", "error": "error"}


def _detector(args):
    from .detector import Detector

    return Detector(args.model, threads=args.threads)


def _line(r):
    sc = "  -" if r.get("score") is None else f"{r['score']:3d}"
    extra = f"  ({r['error']})" if r.get("error") else ""
    return f"{sc}  {LABEL.get(r.get('verdict'), r.get('verdict')):<12}  {r['path']}{extra}"


def cmd_scan(args):
    from . import library

    for p in args.paths:
        if not Path(p).exists():
            print(f"not found: {p}", file=sys.stderr)
    # Before a scan that can take hours, not after it.
    for out in (args.m3u, args.csv, args.report, args.json if args.json != "-" else None):
        if out and not Path(out).resolve().parent.is_dir():
            print(f"folder not found: {Path(out).resolve().parent}", file=sys.stderr)
            return 2
    if args.tag:
        try:
            import mutagen  # noqa: F401
        except ImportError:
            print("--tag needs mutagen: pip install 'genuinote[tags]'", file=sys.stderr)
            return 2
    files = library.find_audio(args.paths)
    if not files:
        print("No audio files found.", file=sys.stderr)
        return 2
    det = _detector(args)
    cache = None if args.no_cache else library.Cache(library.cache_path(), det.version)
    quiet = args.quiet or args.json == "-"

    def progress(i, n, r):
        if not quiet:
            print(f"[{i}/{n}] " + _line(r), flush=True)

    try:
        results = library.scan(det, files, cache, jobs=args.jobs, progress=progress)
    except KeyboardInterrupt:
        print("\nStopped." + ("" if cache is None else " The next scan continues from here."), file=sys.stderr)
        return 130
    floor = scoring.POSSIBLE_AI if args.include_possible else scoring.LIKELY_AI
    if args.m3u:
        n = library.write_m3u(results, args.m3u, floor)
        print(f"Wrote {n} songs to {args.m3u}", file=sys.stderr)
    if args.csv:
        library.write_csv(results, args.csv)
    if args.report:
        library.write_html(results, args.report, det.version)
        print(f"Report: {Path(args.report).resolve()}", file=sys.stderr)
    if args.tag:
        n = 0
        for r in results:
            if r.get("score") is not None:
                try:
                    if library.write_tags(r):
                        n += 1
                        if cache:
                            cache.put(Path(r["path"]), {k: v for k, v in r.items() if k not in ("path", "cached")})
                except Exception as e:  # noqa: BLE001
                    print(f"could not tag {r['path']}: {e}", file=sys.stderr)
        if cache:
            cache.save()
        print(f"Tagged {n} files ({library.TAG_SCORE}, {library.TAG_VERDICT})", file=sys.stderr)
    if args.json:
        if args.json == "-":
            print(json.dumps({"model": det.version, "summary": library.summary(results), "results": results}, indent=1))
        else:
            library.write_json(results, args.json, det.version)
    s = library.summary(results)
    print(f"\n{s['total']} files: {s[scoring.LIKELY_AI]} likely AI, {s[scoring.POSSIBLE_AI]} possible AI, "
          f"{s[scoring.LIKELY_HUMAN]} likely human, {s[scoring.TOO_SHORT] + s['error']} skipped", file=sys.stderr)
    return 0


def cmd_check(args):
    det = _detector(args)
    out = []
    for p in args.files:
        try:
            r = det.check_file(p)
        except Exception as e:  # noqa: BLE001
            r = {"path": p, "verdict": "error", "error": str(e)}
        out.append(r)
        if not args.json:
            print(_line(r))
            if r.get("clips"):
                print("      clip logits:", ", ".join(f"{c:+.2f}" for c in r["clips"]),
                      f"(likely > {det.thresholds['likely']:+.2f}, possible > {det.thresholds['possible']:+.2f})")
    if args.json:
        print(json.dumps(out, indent=1))
    return 1 if any(r["verdict"] == "error" for r in out) else 0


def cmd_selftest(args):
    """Score two reference clips shipped with the model: one AI-generated, one human recording."""
    from huggingface_hub import hf_hub_download

    det = _detector(args)
    repo = args.model if args.model and not Path(args.model).exists() else "Boazcohen/genuinote"
    cases = [("samples/ai.mp3", scoring.POSSIBLE_AI), ("samples/human.mp3", None)]
    ok = True
    for name, want in cases:
        if args.model and Path(args.model).exists() and (Path(args.model) / name).exists():
            path = str(Path(args.model) / name)
        else:
            path = hf_hub_download(repo, name)
        r = det.check_file(path)
        good = scoring.at_least(r["verdict"], want) if want else r["verdict"] == scoring.LIKELY_HUMAN
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {name}: {LABEL[r['verdict']]} (score {r['score']})")
    print("Self-test passed." if ok else "Self-test FAILED.")
    return 0 if ok else 1


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        # Output sent to a file on Windows uses an old code page that lacks most of the world's letters.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(prog="genuinote", description="Find AI-generated songs in your own music library, locally.")
    ap.add_argument("--version", action="version", version=f"genuinote {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", help="local model folder or Hugging Face repo id (default: Boazcohen/genuinote)")
    common.add_argument("--threads", type=int, help="CPU threads for the model")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", parents=[common], help="scan files or folders")
    s.add_argument("paths", nargs="+")
    s.add_argument("--report", metavar="FILE.html", help="write an HTML report")
    s.add_argument("--m3u", metavar="FILE.m3u", help="write a playlist of flagged songs")
    s.add_argument("--csv", metavar="FILE.csv")
    s.add_argument("--json", metavar="FILE", help="write JSON results ('-' for stdout)")
    s.add_argument("--tag", action="store_true", help=f"write the score into each file's tags (needs genuinote[tags])")
    s.add_argument("--include-possible", action="store_true", help="playlist also gets 'possible AI' songs")
    s.add_argument("--jobs", type=int, default=2, help="decoding threads (default 2)")
    s.add_argument("--no-cache", action="store_true")
    s.add_argument("-q", "--quiet", action="store_true")
    s.set_defaults(fn=cmd_scan)

    c = sub.add_parser("check", parents=[common], help="score single files and show per-clip detail")
    c.add_argument("files", nargs="+")
    c.add_argument("--json", action="store_true")
    c.set_defaults(fn=cmd_check)

    t = sub.add_parser("selftest", parents=[common], help="check the install on two reference clips")
    t.set_defaults(fn=cmd_selftest)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
