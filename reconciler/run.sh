#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="${SCRIPT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

# Support either flags (--register-a ...) or default filenames
if [[ "$#" -gt 0 ]]; then
  if [[ "$1" == -* ]]; then
    CMD=("${PYTHON_BIN}" -m reconciler reconcile "$@")
  else
    REG_A="${1:-register_a.csv}"
    REG_B="${2:-register_b.csv}"
    OUT="${3:-matches.csv}"
    CMD=("${PYTHON_BIN}" -m reconciler reconcile --register-a "${REG_A}" --register-b "${REG_B}" --output "${OUT}")
  fi
else
  REG_A="register_a.csv"
  REG_B="register_b.csv"
  OUT="matches.csv"
  if [[ ! -f "${REG_A}" && -f "${SCRIPT_DIR}/register_a.csv" ]]; then
    REG_A="${SCRIPT_DIR}/register_a.csv"
  fi
  if [[ ! -f "${REG_B}" && -f "${SCRIPT_DIR}/register_b.csv" ]]; then
    REG_B="${SCRIPT_DIR}/register_b.csv"
  fi
  CMD=("${PYTHON_BIN}" -m reconciler reconcile --register-a "${REG_A}" --register-b "${REG_B}" --output "${OUT}")
fi

if command -v taskset >/dev/null 2>&1; then
  exec taskset -c 0 "${CMD[@]}"
else
  exec "${CMD[@]}"
fi
