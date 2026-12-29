import json
import math
import wave
from pathlib import Path

import numpy as np
import pytest

from genuinote import library, scoring
from genuinote.audio import load
from genuinote.detector import Detector

T = {"likely": 2.0, "possible": 0.5}


# ---------------------------------------------------------------- scoring

def test_crop_starts_spread_over_span():
    s = scoring.crop_starts(1000, 100, 4, (0.1, 0.9))
    assert s == [100, 333, 566, 800]  # same positions prep.py validated on
    assert all(x + 100 <= 900 for x in s)


def test_crop_starts_short_and_too_short():
    assert scoring.crop_starts(99, 100) == []
    # 120 samples: the 10-90 % span can't hold a clip -> clips from the start, as many as fit
    assert scoring.crop_starts(120, 100, 4) == [0]
    assert scoring.crop_starts(250, 100, 4) == [25, 58, 91, 125]
    assert scoring.crop_starts(1000, 100, 1) == [450]


def test_verdict_bands_and_display_score():
    assert scoring.verdict(2.5, T) == scoring.LIKELY_AI
    assert scoring.verdict(1.0, T) == scoring.POSSIBLE_AI
    assert scoring.verdict(0.5, T) == scoring.LIKELY_HUMAN  # threshold itself is not flagged
    assert scoring.display_score(0.5, T) == 50
    assert scoring.display_score(2.0, T) == 75
    assert scoring.display_score(-10, T) < 5 and scoring.display_score(10, T) > 95


def test_at_least_ordering():
    assert scoring.at_least(scoring.LIKELY_AI, scoring.POSSIBLE_AI)
    assert not scoring.at_least(scoring.POSSIBLE_AI, scoring.LIKELY_AI)
    assert not scoring.at_least("error", scoring.LIKELY_HUMAN)


def test_aggregate_mean():
    assert scoring.aggregate([1, 2, 3]) == 2
    with pytest.raises(ValueError):
        scoring.aggregate([])


# ---------------------------------------------------------------- audio + detector (fake model)

def write_wav(path, seconds, sr=44100, freq=440.0, stereo=True):
    t = np.arange(int(seconds * sr)) / sr
    x = (0.3 * np.sin(2 * math.pi * freq * t) * 32767).astype("<i2")
    if stereo:
        x = np.stack([x, x], 1).reshape(-1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2 if stereo else 1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.tobytes())


def test_load_resamples_to_mono_32k(tmp_path):
    p = tmp_path / "tone.wav"
    write_wav(p, 3.0)
    x = load(str(p), 32000)
    assert x.dtype == np.float32 and x.ndim == 1
    assert abs(len(x) - 96000) < 400
    assert 0.15 < np.abs(x).max() < 0.35


class FakeSession:
    """Returns a logit equal to 10x the clip's mean absolute amplitude, so tests control the result."""

    def __init__(self):
        self.calls = []

    def run(self, _, feed):
        a = feed["audio"]
        self.calls.append(a.shape)
        return [np.abs(a).mean(1) * 10]


def fake_detector():
    d = Detector.__new__(Detector)
    d.config = {"crops": 4, "crop_span": [0.1, 0.9]}
    d.sess, d.sr, d.clip, d.thresholds, d.version = FakeSession(), 32000, 32000, T, "test"
    return d


def test_detector_samples_verdicts():
    d = fake_detector()
    loud = np.full(32000 * 20, 0.3, dtype=np.float32)  # logit 3 -> likely AI
    r = d.check_samples(loud)
    assert r["verdict"] == scoring.LIKELY_AI and len(r["clips"]) == 4 and d.sess.calls[-1] == (4, 32000)
    quiet = np.full(32000 * 20, 0.01, dtype=np.float32)
    assert d.check_samples(quiet)["verdict"] == scoring.LIKELY_HUMAN
    assert d.check_samples(np.zeros(1000, np.float32))["verdict"] == scoring.TOO_SHORT


# ---------------------------------------------------------------- library

def make_library(tmp_path):
    (tmp_path / "a").mkdir()
    write_wav(tmp_path / "a" / "loud.wav", 12)
    write_wav(tmp_path / "a" / "short.wav", 0.5)
    (tmp_path / "a" / "notes.txt").write_text("not audio")
    (tmp_path / "a" / "broken.mp3").write_bytes(b"not really an mp3")
    return tmp_path / "a"


def test_scan_cache_and_outputs(tmp_path):
    lib = make_library(tmp_path)
    files = library.find_audio([str(lib)])
    assert [f.name for f in files] == ["broken.mp3", "loud.wav", "short.wav"]
    d = fake_detector()
    cache = library.Cache(tmp_path / "cache.json", "test")
    res = library.scan(d, files, cache)
    by = {Path(r["path"]).name: r for r in res}
    assert by["broken.mp3"]["verdict"] == "error"
    assert by["short.wav"]["verdict"] == scoring.TOO_SHORT
    assert by["loud.wav"]["verdict"] in (scoring.LIKELY_AI, scoring.POSSIBLE_AI)  # 0.3 sine -> mean |x| ~0.19

    # second scan comes from the cache, no model calls
    n_calls = len(d.sess.calls)
    cache2 = library.Cache(tmp_path / "cache.json", "test")
    res2 = library.scan(d, files, cache2)
    assert len(d.sess.calls) == n_calls
    assert {Path(r["path"]).name for r in res2 if r.get("cached")} == {"loud.wav", "short.wav"}
    # a new model version ignores old entries
    assert library.Cache(tmp_path / "cache.json", "other").get(lib / "loud.wav") is None

    m3u = tmp_path / "flagged.m3u"
    n = library.write_m3u(res, str(m3u), scoring.POSSIBLE_AI)
    lines = m3u.read_text(encoding="utf-8").splitlines()
    assert n == 1 and lines[0] == "#EXTM3U" and lines[-1].endswith("loud.wav") and not Path(lines[-1]).is_absolute()

    library.write_csv(res, str(tmp_path / "r.csv"))
    library.write_json(res, str(tmp_path / "r.json"), "test")
    assert json.loads((tmp_path / "r.json").read_text())["summary"]["total"] == 3
    library.write_html(res, str(tmp_path / "r.html"), "test")
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "loud.wav" in page and "not proof" in page


def test_html_escapes_names(tmp_path):
    res = [{"path": str(tmp_path / "<script>x.mp3"), "verdict": scoring.LIKELY_AI, "score": 90, "duration": 1}]
    library.write_html(res, str(tmp_path / "r.html"), "t")
    assert "<script>x" not in (tmp_path / "r.html").read_text(encoding="utf-8")


def test_write_tags_flac_and_mp3(tmp_path):
    mutagen = pytest.importorskip("mutagen")
    import av

    def encode(path, codec):
        write_wav(tmp_path / "src.wav", 1)
        with av.open(str(tmp_path / "src.wav")) as src, av.open(str(path), "w") as dst:
            o = dst.add_stream(codec, rate=44100)
            for frame in src.decode(audio=0):
                for p in o.encode(frame):
                    dst.mux(p)
            for p in o.encode(None):
                dst.mux(p)

    for name, codec in (("t.flac", "flac"), ("t.mp3", "libmp3lame")):
        p = tmp_path / name
        try:
            encode(p, codec)
        except Exception:  # encoder missing in this PyAV build
            continue
        assert library.write_tags({"path": str(p), "score": 81, "verdict": scoring.LIKELY_AI})
        f = mutagen.File(str(p))
        text = str(f.tags)
        assert "81" in text and library.TAG_SCORE in text.upper()


def encode_mp3(path, seconds=12, stereo=True):
    import av

    wav = path.with_suffix(".src.wav")
    write_wav(wav, seconds, stereo=stereo)
    with av.open(str(wav)) as src, av.open(str(path), "w") as dst:
        o = dst.add_stream("libmp3lame", rate=44100, layout="stereo" if stereo else "mono")
        for frame in src.decode(audio=0):
            for p in o.encode(frame):
                dst.mux(p)
        for p in o.encode(None):
            dst.mux(p)
    wav.unlink()


def test_damaged_and_mixed_mp3_still_load(tmp_path):
    a, b = tmp_path / "a.mp3", tmp_path / "b.mp3"
    encode_mp3(a)
    encode_mp3(b, stereo=False)
    good = len(load(str(a)))
    raw = bytearray(a.read_bytes())
    mid = len(raw) // 2
    raw[mid:mid + 3000] = bytes(range(250)) * 12
    (tmp_path / "damaged.mp3").write_bytes(bytes(raw))
    assert len(load(str(tmp_path / "damaged.mp3"))) > 0.9 * good
    (tmp_path / "mixed.mp3").write_bytes(a.read_bytes() + b.read_bytes())
    assert len(load(str(tmp_path / "mixed.mp3"))) > 1.9 * good


def test_scan_keeps_few_decoded_songs(tmp_path, monkeypatch):
    import threading
    import time

    held, most, lock = 0, 0, threading.Lock()

    def fake_load(path, sr):
        nonlocal held, most
        with lock:
            held += 1
            most = max(most, held)
        return np.zeros(10, np.float32)

    class Slow:
        sr, version = 32000, "t"

        def check_samples(self, x):
            nonlocal held
            time.sleep(0.01)
            with lock:
                held -= 1
            return {"verdict": scoring.LIKELY_HUMAN, "score": 1, "duration": 1}

    monkeypatch.setattr(library, "load", fake_load)
    res = library.scan(Slow(), [tmp_path / f"{i}.mp3" for i in range(60)], jobs=2)
    assert len(res) == 60 and all(r["verdict"] == scoring.LIKELY_HUMAN for r in res)
    assert most <= 6


def test_interrupted_scan_keeps_its_results(tmp_path):
    lib = make_library(tmp_path)
    cache = library.Cache(tmp_path / "c.json", "test")

    def stop(i, n, r):
        if r["path"].endswith("loud.wav"):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        library.scan(fake_detector(), library.find_audio([str(lib)]), cache, progress=stop)
    assert library.Cache(tmp_path / "c.json", "test").get(lib / "loud.wav")


def test_damaged_cache_and_missing_file(tmp_path):
    for text in ("[]", '"x"', "{"):
        (tmp_path / "c.json").write_text(text)
        c = library.Cache(tmp_path / "c.json", "test")
        assert c.get(tmp_path / "gone.mp3") is None
        c.put(tmp_path / "gone.mp3", {})
        c.save()


def test_csv_puts_errors_last(tmp_path):
    rs = [{"path": "e", "verdict": "error"}, {"path": "z", "verdict": "likely_human", "score": 0},
          {"path": "n", "verdict": "likely_ai", "score": 90}]
    library.write_csv(rs, str(tmp_path / "r.csv"))
    assert [x.split(",")[0] for x in (tmp_path / "r.csv").read_text().splitlines()[1:]] == ["n", "z", "e"]


def test_scan_checks_outputs_first_and_prints_any_name(tmp_path, monkeypatch, capsys):
    import io
    import sys

    from genuinote import cli

    write_wav(tmp_path / "\u05e9\u05d9\u05e8 \u65e5\u672c.wav", 2)
    monkeypatch.setattr(cli, "_detector", lambda a: pytest.fail("started scanning"))
    assert cli.main(["scan", str(tmp_path), "--csv", str(tmp_path / "no" / "x.csv")]) == 2
    monkeypatch.setattr(cli, "_detector", lambda a: fake_detector())
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", out)
    assert cli.main(["scan", str(tmp_path), "--no-cache", "--csv", str(tmp_path / "x.csv")]) == 0
    assert "\u05e9" in (tmp_path / "x.csv").read_text(encoding="utf-8")


def test_tagging_keeps_id3v23(tmp_path):
    id3 = pytest.importorskip("mutagen.id3")
    p = tmp_path / "t.mp3"
    encode_mp3(p, 1)
    t = id3.ID3()
    t.add(id3.TIT2(encoding=1, text=["Name"]))
    t.add(id3.TYER(encoding=0, text=["1999"]))
    t.save(p, v2_version=3)
    assert library.write_tags({"path": str(p), "score": 81, "verdict": scoring.LIKELY_AI})
    after = id3.ID3(p, translate=False)
    assert after.version[1] == 3 and str(after["TYER"]) == "1999" and str(after["TIT2"]) == "Name"
    assert str(after["TXXX:" + library.TAG_SCORE]) == "81"


def test_load_equals_resampling_frame_by_frame(tmp_path):
    import av

    p = tmp_path / "s.mp3"
    encode_mp3(p, 4.3)
    rs, want = av.AudioResampler(format="s16", layout="mono", rate=32000), []
    with av.open(str(p)) as c:
        for f in [*c.decode(audio=0), None]:
            want += [x.to_ndarray().reshape(-1) for x in rs.resample(f)]
    assert np.array_equal(load(p), np.concatenate(want).astype(np.float32) / 32768)
