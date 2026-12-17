#!/bin/bash
# Run the matched 4SAIL study from anywhere on the Ecole checkout. Keep the original ATCG environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
python=../ATCG-FM/.venv/bin/python
runtime="$PWD/runs/ATCG-FM-E0009"
if [[ ! -x "$python" || ! -d "$runtime/packages" ]]; then
    echo 'Missing the ATCG interpreter or pinned worktree. See experiments/E000/README.md section 8.' >&2
    exit 1
fi
if [[ "$(git -C "$runtime" rev-parse HEAD)" != dba48467f2840e3e862c94262aee0f282093eb7e ]] ||
   [[ -n "$(git -C "$runtime" status --porcelain -- packages)" ]]; then
    echo 'Expected the clean E000.9 ATCG packages at dba48467.' >&2
    exit 1
fi
P="$runtime/packages"
export PYTHONPATH="$P/atcg-runtime/src:$P/atcg-models/src:$P/atcg-sequence/src"
export PYTORCH_ENABLE_MPS_FALLBACK=0
driver=sail_study.py
if [[ "${1:-}" == extend ]]; then
    driver=sail_exposure.py
    shift
fi
if [[ "${1:-}" == full && -x /usr/bin/caffeinate ]]; then
    /usr/bin/caffeinate -i -w "$$" &
fi
exec "$python" -u "experiments/E000/$driver" "$@"
