#!/usr/bin/env bash
set -euo pipefail
model=${1:-${MODEL_ID:-tuned}}
if (( $# )); then shift; fi
if (( $# )); then seeds=("$@"); else read -ra seeds <<< "${SEEDS:-42 43 44}"; fi
cmd=(python competition/pasal-release/run_entry.py generate "$model" "${seeds[@]}")
if [[ -n "${PASAL_DATA:-}" ]]; then cmd+=(--data "$PASAL_DATA"); fi
if [[ -n "${OUT_DIR:-}" ]]; then cmd+=(--out "$OUT_DIR"); fi
exec "${cmd[@]}"
