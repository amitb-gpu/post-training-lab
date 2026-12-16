#!/usr/bin/env bash
# Reproduce the study from a fresh clone:   bash reproduce.sh
# Set up and run the tests only:            bash reproduce.sh --check
#
# Needs conda, an NVIDIA GPU with about 24 GB free, and a driver new enough for CUDA 13.0.
# Fresh results go to repro/ so they can be compared with the committed results/.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .conda/bin/python ]; then
  command -v conda >/dev/null || { echo "conda is required"; exit 1; }
  conda create -y -p .conda python=3.12
fi
PY=.conda/bin/python
$PY -m pip install -q -r requirements.txt
$PY scripts/smoke_gpu.py
$PY scripts/freeze_splits.py
$PY -m pytest -q
if [ "${1:-}" = "--check" ]; then exit 0; fi

$PY -u -m ptlab.pipeline --out repro
echo; echo "committed results:"; cat results/table.md
echo; echo "your results:";      cat repro/table.md
