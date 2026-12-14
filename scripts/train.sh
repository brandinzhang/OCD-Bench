#!/usr/bin/env bash
# Optional first-run setup installs into a project-local environment only.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
if [[ "${1:-}" == --setup ]]; then
  shift
  if [[ ! -x .venv/bin/python ]]; then
    "${PYTHON:-python3.12}" -m venv .venv
  fi
  interpreter=.venv/bin/python
  "$interpreter" -m pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
  "$interpreter" -m pip install -r requirements.txt
elif [[ -n "${PYTHON:-}" ]]; then
  interpreter="$PYTHON"
elif [[ -x .venv/bin/python ]]; then
  interpreter=.venv/bin/python
else
  interpreter=python3
fi
exec "$interpreter" -u train.py "$@"
