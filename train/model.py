"""Genuinote model: a small CNN on a log-power spectrogram of a 10 s mono clip at 32 kHz.

The STFT is a fixed 1-D convolution (cos/sin kernels), so the exported ONNX graph takes raw
waveform and runs anywhere onnxruntime does (CPU, browser) without an STFT operator.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 32000
CLIP_S = 10
CLIP = SR * CLIP_S
NFFT = 1024
HOP = 512
NBINS = NFFT // 2 + 1


class LogSpec(nn.Module):
    def __init__(self):
        super().__init__()
        n = torch.arange(NFFT, dtype=torch.float64)
        k = torch.arange(NBINS, dtype=torch.float64)
        win = torch.hann_window(NFFT, periodic=True, dtype=torch.float64)
        ang = 2 * math.pi * k[:, None] * n[None, :] / NFFT
        w = torch.cat([torch.cos(ang) * win, -torch.sin(ang) * win])[:, None, :]
        self.register_buffer("w", w.float(), persistent=False)

    def forward(self, x):  # (B, T) -> (B, F, frames)
        y = F.conv1d(x[:, None, :], self.w, stride=HOP)
        re, im = y[:, :NBINS], y[:, NBINS:]
        return torch.log(re * re + im * im + 1e-8)


def _block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
    )


class Genuinote(nn.Module):
    def __init__(self, ch=(16, 32, 64, 128, 192, 256)):
        super().__init__()
        self.front = LogSpec()
        layers, i = [], 1
        for c in ch:
            layers += [_block(i, c), nn.MaxPool2d(2)]
            i = c
        self.cnn = nn.Sequential(*layers)
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(2 * i, 1)

    def spec(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = self.front(x.float())
            z = (z - z.mean((1, 2), keepdim=True)) / (z.std((1, 2), keepdim=True) + 1e-5)
        return z

    def classify(self, z):
        h = self.cnn(z[:, None])
        h = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
        return self.head(self.drop(h)).squeeze(1)

    def forward(self, x):  # waveform (B, CLIP) in [-1, 1] -> logit (B,) ; >0 means AI-generated
        return self.classify(self.spec(x))


def random_eq(z, db=4.0):
    """Training-only: add a smooth random tilt/curve over frequency (in normalised log-power units)
    so the model can't lean on overall tone or mastering style."""
    b, f, _ = z.shape
    t = torch.linspace(-1, 1, f, device=z.device)
    basis = torch.stack([t, t * t - 1 / 3, t ** 3 - 0.6 * t])  # (3, F)
    coef = (torch.rand(b, 3, device=z.device) * 2 - 1) * (db / 10 * math.log(10)) / 3
    curve = coef @ basis  # (B, F)
    return z + (curve / (z.std() + 1e-5))[:, :, None]
