"""Export best.pt to ONNX (waveform in, logit out), check it against PyTorch, write config.json.

Usage: python export.py --run /content/run --out /content/export --version 0.1.0
"""
import argparse
import json
import os

import numpy as np
import torch

from model import CLIP, HOP, NFFT, SR, Genuinote


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="0.1.0")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    model = Genuinote()
    model.load_state_dict(torch.load(f"{a.run}/best.pt", map_location="cpu"))
    model.eval()
    x = torch.from_numpy(np.random.default_rng(0).uniform(-0.5, 0.5, (2, CLIP)).astype(np.float32))
    path = f"{a.out}/model.onnx"
    torch.onnx.export(model, (x,), path, input_names=["audio"], output_names=["logit"],
                      dynamic_axes={"audio": {0: "batch"}, "logit": {0: "batch"}},
                      opset_version=17, dynamo=False)

    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    got = sess.run(None, {"audio": x.numpy()})[0]
    with torch.no_grad():
        want = model(x).numpy()
    diff = float(np.abs(got - want).max())
    print("max |onnx - torch| =", diff)
    assert diff < 1e-2, diff

    report = json.load(open(f"{a.run}/report.json"))
    cfg = {
        "model": "genuinote", "version": a.version, "sample_rate": SR, "clip_samples": CLIP,
        "n_fft": NFFT, "hop": HOP, "crops": 4, "crop_span": [0.10, 0.90],
        "thresholds_logit": report["thresholds_logit"],
        "test": report.get("test"), "val": report.get("val"),
    }
    json.dump(cfg, open(f"{a.out}/config.json", "w"), indent=1)
    torch.save(model.state_dict(), f"{a.out}/model.pt")
    print("EXPORT_DONE", os.path.getsize(path) // 1024, "KB")


if __name__ == "__main__":
    main()
