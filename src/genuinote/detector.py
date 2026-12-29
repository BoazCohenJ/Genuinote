"""Run the Genuinote model on songs. Needs onnxruntime + PyAV only (no torch)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from . import scoring
from .audio import load

DEFAULT_REPO = "Boazcohen/genuinote"


def _resolve(model: str | None) -> Path:
    if model and Path(model).exists():
        return Path(model)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model or DEFAULT_REPO, allow_patterns=["model.onnx", "config.json"]))


class Detector:
    def __init__(self, model: str | None = None, threads: int | None = None):
        """model: local folder with model.onnx + config.json, or a Hugging Face repo id
        (default: the published model, downloaded once and cached)."""
        import onnxruntime as ort

        path = _resolve(model)
        self.config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        opts = ort.SessionOptions()
        # The model takes a tenth of a second per song. More threads hardly speed it up, and by default they
        # keep every core busy while waiting for the next song, which slows the decoding down.
        opts.intra_op_num_threads = threads or max(1, min(4, (os.cpu_count() or 8) // 2))
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.sess = ort.InferenceSession(str(path / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        self.sr = int(self.config["sample_rate"])
        self.clip = int(self.config["clip_samples"])
        self.thresholds = self.config["thresholds_logit"]
        self.version = self.config.get("version", "?")

    def clip_logits(self, samples: np.ndarray) -> list[float]:
        starts = scoring.crop_starts(len(samples), self.clip, self.config.get("crops", 4),
                                     self.config.get("crop_span", (0.10, 0.90)))
        if not starts:
            return []
        batch = np.stack([samples[s:s + self.clip] for s in starts]).astype(np.float32)
        return [float(v) for v in self.sess.run(None, {"audio": batch})[0]]

    def check_samples(self, samples: np.ndarray) -> dict:
        logits = self.clip_logits(samples)
        dur = round(len(samples) / self.sr, 1)
        if not logits:
            return {"verdict": scoring.TOO_SHORT, "score": None, "logit": None, "clips": [], "duration": dur}
        song = scoring.aggregate(logits)
        return {
            "verdict": scoring.verdict(song, self.thresholds),
            "score": scoring.display_score(song, self.thresholds),
            "logit": round(song, 3),
            "clips": [round(v, 3) for v in logits],
            "duration": dur,
        }

    def check_file(self, path: str) -> dict:
        return {"path": str(path), **self.check_samples(load(path, self.sr))}


__all__ = ["Detector"]
