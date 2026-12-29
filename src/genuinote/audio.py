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
        rs, fmt, error = None, None, None

        def add(frames):
            nonlocal total
            for f in frames:
                x = f.to_ndarray().reshape(-1)
                out.append(x)
                total += len(x)

        # Packet by packet: old MP3s often have a damaged frame or two, or change between mono and
        # stereo on the way. Players skip over that, so it must not reject the whole song.
        for packet in c.demux(stream):
            try:
                frames = packet.decode()
            except av.error.InvalidDataError as e:
                error = e
                continue
            for frame in frames:
                now = (frame.format.name, frame.layout.name, frame.sample_rate)
                if now != fmt:
                    if rs:
                        add(rs.resample(None))
                    rs, fmt = av.AudioResampler(format="s16", layout="mono", rate=sr), now
                add(rs.resample(frame))
            if total >= limit:
                break
        if rs:
            add(rs.resample(None))
    if not out:
        if error:
            raise error
        return np.zeros(0, dtype=np.float32)
    return (np.concatenate(out)[:limit].astype(np.float32) / 32768.0)
