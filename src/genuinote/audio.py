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
        fifo = av.AudioFifo()

        # A frame is only about 20 ms. Resampling a second at a time gives the same samples with far
        # fewer trips through Python, where decoding threads wait for each other.
        def add(end=False):
            nonlocal total
            frame = fifo.read(0, True) if fifo.samples else None
            frames = rs.resample(frame) if frame else []
            if end:
                frames += rs.resample(None)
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
                        add(end=True)
                    fifo = av.AudioFifo()
                    rs, fmt = av.AudioResampler(format="s16", layout="mono", rate=sr), now
                frame.pts = None  # the times don't matter, and damaged files have odd ones
                fifo.write(frame)
                if fifo.samples >= frame.sample_rate:
                    add()
            if total >= limit:
                break
        if rs:
            add(end=True)
    if not out:
        if error:
            raise error
        return np.zeros(0, dtype=np.float32)
    return (np.concatenate(out)[:limit].astype(np.float32) / 32768.0)
