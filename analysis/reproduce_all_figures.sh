#!/usr/bin/env bash
# Resolve the interpreter before starting the Python stage runner.
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ -n "${PAPER_PYTHON:-}" ]]; then
    py=$(command -v "$PAPER_PYTHON") || { echo "Invalid PAPER_PYTHON" >&2; exit 2; }
elif [[ -n "${CONDA_PREFIX:-}" && "${CONDA_DEFAULT_ENV:-}" == "${PAPER_ENV:-retina_dm_repro}" ]]; then
    py="$CONDA_PREFIX/bin/python"
else
    py=""
    for base in "$HOME/anaconda3" "$HOME/miniconda3" "$HOME/mambaforge" "$HOME/miniforge3" /opt/conda /usr/local/conda; do
        candidate="$base/envs/${PAPER_ENV:-retina_dm_repro}/bin/python"
        if [[ -x "$candidate" ]]; then py="$candidate"; break; fi
    done
    if [[ -z "$py" ]]; then py=$(command -v python3); fi
fi
export PATH="$(dirname -- "$py"):$PATH"
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
exec "$py" scripts/setup/reproduce.py "$@"
