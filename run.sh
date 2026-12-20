#!/usr/bin/env bash
# One command to rerun everything. Needs TABPFN_TOKEN in the environment.
set -euo pipefail
cd "$(dirname "$0")"
if [ -z "${TABPFN_TOKEN:-}" ]; then echo "TABPFN_TOKEN: unset"; exit 1; else echo "TABPFN_TOKEN: set"; fi
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
python run_experiments.py --settings off,think-micro --seeds 0,1,2
python analyze.py
python build_docs.py
