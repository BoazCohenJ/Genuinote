"""Decode any audio file to mono float32 at the model's sample rate, with PyAV (bundled FFmpeg)."""
from __future__ import annotations

import numpy as np

AUDIO_EXTS = {".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".oga", ".wav", ".wma", ".aiff", ".aif",
              ".alac", ".ape", ".wv", ".mka", ".webm", ".mp4"}


def load(path: str, sr: int = 32000, max_seconds: float = 1800) -> np.ndarray:
    """Return mono float32 samples in [-1, 1]. Raises on files with no audio stream."""
    import av

    out = []
    total, limit = 0, int(max_seconds * sr)
    with av.open(str(path)) as c:
        stream = next((s for s in c.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError("no audio stream")
        rs = av.AudioResampler(format="s16", layout="mono", rate=sr)
        for frame in c.decode(stream):
            for f in rs.resample(frame):
                a = f.to_ndarray().reshape(-1)
                out.append(a)
                total += len(a)
            if total >= limit:
                break
        for f in rs.resample(None):
            out.append(f.to_ndarray().reshape(-1))
    if not out:
        return np.zeros(0, dtype=np.float32)
    return (np.concatenate(out)[:limit].astype(np.float32) / 32768.0)
