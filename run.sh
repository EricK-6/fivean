#!/bin/bash
cd "$(dirname "$0")"
if [ ! -x .venv.nosync/bin/python ]; then ./setup.sh || exit 1; fi
exec .venv.nosync/bin/python run.py "$@"
