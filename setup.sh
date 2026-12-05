#!/bin/bash
# One-time setup: creates .venv.nosync with Python 3.10-3.12 and installs dependencies.
# (".nosync" stops iCloud Drive from syncing the 1 GB environment if this folder is on Desktop.)
set -e
cd "$(dirname "$0")"
VENV=.venv.nosync
PY=""
for v in 3.12 3.11 3.10; do
  for p in "python$v" "/opt/homebrew/bin/python$v" "/usr/local/bin/python$v"; do
    if command -v "$p" >/dev/null 2>&1; then PY="$p"; break 2; fi
  done
done
if [ -z "$PY" ]; then
  echo "Need Python 3.10-3.12 (MediaPipe doesn't support newer yet)."
  echo "Install one with:  brew install python@3.11"
  exit 1
fi
echo "Using $($PY --version)"
[ -d "$VENV" ] || "$PY" -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip -q
"$VENV/bin/python" -m pip install -r requirements.txt
mkdir -p models
if [ ! -f models/hand_landmarker.task ]; then
  echo "Downloading MediaPipe hand model..."
  curl -sSfL -o models/hand_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
fi
[ -f models/sketch_cnn.pt ] || "$VENV/bin/python" train/train_sketch.py
if [ ! -f models/asl_mlp.pt ]; then
  if [ -f data.nosync/asl_public.npz ]; then "$VENV/bin/python" train/train_asl.py
  else echo "No ASL data: see README (Retraining)."; fi
fi
echo "Done. Start with ./run.sh  (or double-click HandLab.command)"
