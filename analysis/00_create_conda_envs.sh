#!/usr/bin/env bash
# Step 00 for the whole paper: create the environment every stage needs.
#
#   ./00_create_conda_envs.sh            create it if missing
#   ./00_create_conda_envs.sh --force    remove and recreate it
#   ./00_create_conda_envs.sh --check    only report what is present
#
# One environment, retina_dm_repro, satisfies every figure including the
# Leica .lif reading in Figure 2. The pinned specification is
# scripts/setup/requirements-lock.txt. On success the script prints the interpreter
# path; export it as PAPER_PYTHON and every documented command works.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PAPER_ROOT="$SCRIPT_DIR"
ENV_FILE="${PAPER_ROOT}/scripts/setup/environment.yml"
ENV_NAME="${PAPER_ENV:-retina_dm_repro}"
FORCE=0
CHECK_ONLY=0

while (($#)); do
  case "$1" in
    --force) FORCE=1 ;;
    --check) CHECK_ONLY=1 ;;
    -h|--help) sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
  esac
  shift
done

[[ -f "$ENV_FILE" ]] || { printf 'Missing environment specification: %s\n' "$ENV_FILE" >&2; exit 2; }

CONDA_BIN=""
if [[ -n "${CONDA_EXE:-}" && -x "${CONDA_EXE}" ]]; then
  CONDA_BIN="$CONDA_EXE"
elif command -v conda >/dev/null 2>&1; then
  CONDA_BIN="$(command -v conda)"
else
  for candidate in \
    "$HOME/anaconda3/bin/conda" "$HOME/miniconda3/bin/conda" \
    "$HOME/mambaforge/bin/conda" "$HOME/miniforge3/bin/conda" \
    /opt/conda/bin/conda /usr/local/bin/conda; do
    [[ -x "$candidate" ]] && { CONDA_BIN="$candidate"; break; }
  done
fi
[[ -n "$CONDA_BIN" ]] || { printf 'Cannot locate conda. Set CONDA_EXE.\n' >&2; exit 2; }

CONDA_ROOT="$("$CONDA_BIN" info --base)"
[[ "$ENV_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || { echo 'Invalid PAPER_ENV' >&2; exit 2; }
ENV_PREFIX="${CONDA_ROOT}/envs/${ENV_NAME}"

if [[ -x "${ENV_PREFIX}/bin/python" ]]; then
  if ((CHECK_ONLY)); then
    printf 'present: %s\n%s\n' "$ENV_NAME" "${ENV_PREFIX}/bin/python"; exit 0
  fi
  if ((FORCE)); then
    printf 'Removing %s\n' "$ENV_PREFIX"
    "$CONDA_BIN" env remove -p "$ENV_PREFIX" -y
  else
    printf '%s already exists.\n%s\n' "$ENV_NAME" "${ENV_PREFIX}/bin/python"
    exit 0
  fi
fi

if ((CHECK_ONLY)); then printf 'absent: %s\n' "$ENV_NAME"; exit 1; fi

printf 'Creating %s from %s\n' "$ENV_NAME" "$ENV_FILE"
"$CONDA_BIN" env create --prefix "$ENV_PREFIX" -f "$ENV_FILE"
"${ENV_PREFIX}/bin/python" -m pip install -r "$PAPER_ROOT/scripts/setup/requirements-lock.txt"
"${ENV_PREFIX}/bin/python" -m pip check
printf '\nPAPER_PYTHON=%s\n' "${ENV_PREFIX}/bin/python"
