"""Build train/Genuinote_train.ipynb: a one-click Colab notebook that embeds the training scripts."""
import json
from pathlib import Path

HERE = Path(__file__).parent
FILES = ["model.py", "prep.py", "train.py", "export.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


cells = [md("# Train Genuinote\n\nReproduces the published model: streams AI-generated (Suno, Udio) and human "
            "(MTG-Jamendo, FMA) music from Hugging Face, trains a small spectrogram CNN, exports ONNX.\n\n"
            "Runtime: **L4 GPU** (about 4-5 hours, ~11 compute units). Add an `HF_TOKEN` Colab secret to avoid "
            "Hugging Face rate limits. Set `SCALE = 0.01` for a 10-minute trial run.")]
for f in FILES:
    cells.append(code(f"%%writefile {f}\n" + (HERE / f).read_text(encoding="utf-8")))
cells.append(code(
    "import os\n"
    "try:\n    from google.colab import userdata\n    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')\n"
    "except Exception:\n    pass\n"
    "SCALE = 1.0\nEPOCHS = 12\n"
    "!pip -q install onnx onnxruntime\n"
    "!python -u prep.py --out /content/data --scale {SCALE} --workers $(nproc)\n"))
cells.append(code("!python -u train.py --data /content/data --out /content/run --epochs {EPOCHS} --workers 8"))
cells.append(code("!python -u export.py --run /content/run --out /content/export\n!ls -la /content/export"))
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "nbformat": 4, "nbformat_minor": 5}
(HERE / "Genuinote_train.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", HERE / "Genuinote_train.ipynb")
