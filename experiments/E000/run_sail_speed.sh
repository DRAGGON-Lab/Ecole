#!/bin/bash
# Isolated 4SAIL CPU speed checks. No training run directories or checkpoint inputs.
set -euo pipefail
cd "$(dirname "$0")/../.."
python=../ATCG-FM/.venv/bin/python
runtime="${SAIL_SPEED_ATCG:-$PWD/runs/ATCG-FM-E00016f}"
if [[ ! -x "$python" || ! -f "$runtime/benchmarks/sail_memory.py" ]]; then
    echo 'Missing the 4SAIL benchmark worktree or ATCG interpreter. See E000 README section 18.' >&2
    exit 1
fi
if [[ "$(git -C "$runtime" rev-parse HEAD)" != 05fb717ed0cfef50c8d66c6c89089d666b471be1 ]] ||
   [[ -n "$(git -C "$runtime" status --porcelain -- benchmarks packages)" ]]; then
    echo 'Expected the clean ATCG-FM benchmark worktree at 05fb717. See section 18.' >&2
    exit 1
fi
P="$runtime/packages"
export PYTHONPATH="$runtime/benchmarks:$P/atcg-runtime/src:$P/atcg-models/src:$P/atcg-sequence/src:$PWD/experiments/E000"
if [[ "${1:-}" == test ]]; then
    "$python" -m pytest -q "$runtime/benchmarks/test_sail_memory.py"
    exec "$python" -m pytest -q experiments/E000/test_sail_speed.py
fi
exec "$python" -u experiments/E000/sail_speed.py "$@"
