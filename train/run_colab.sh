#!/usr/bin/env bash
# Full Genuinote training run on a Colab GPU VM: prep -> train -> export.
# Started detached by colab_train.sh; progress in /content/gn/*.log, final state in /content/gn/status.
set -uo pipefail
cd /content/gn
echo RUNNING > status
fail() { echo "FAILED $1" > status; exit 1; }
pip -q install onnx onnxruntime >> pip.log 2>&1 || fail pip
if [ -f .hf ]; then export HF_TOKEN="$(cat .hf)"; fi
SCALE="${SCALE:-1.0}"
EPOCHS="${EPOCHS:-12}"
python -u prep.py --out /content/data --scale "$SCALE" --workers "$(nproc)" > prep.log 2>&1 || fail prep
du -sh /content/data >> prep.log
python -u train.py --data /content/data --out /content/run --epochs "$EPOCHS" --workers 8 > train.log 2>&1 || fail train
python -u export.py --run /content/run --out /content/export > export.log 2>&1 || fail export
cp /content/run/history.json /content/run/report.json /content/export/ 2>/dev/null
echo ALL_DONE > status
