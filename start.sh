#!/bin/sh
# Linux and macOS: ./start.sh
set -e
cd "$(dirname "$0")"
if [ ! -f .venv/ready ]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet -e .
  .venv/bin/python -m pip install --quiet onnxruntime || echo "The AI part could not be installed. Everything else works."
  touch .venv/ready
fi
exec .venv/bin/python -m depthmind app "$@"
