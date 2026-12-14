#!/usr/bin/env bash
# Single-command 3-seed V3 evaluation for Pasal-CrossRef-gpt-oss-20b inside public.ecr.aws/whitecircle/halo:hopper-1.3.1.
# Evaluates all 487 unseen post-cutoff 2026 items (test_gold 334 + reserve_gold 105 + firecrawl_live_2026 48) + 100 controls.
# Usage:
#   bash competition/pasal_crossref/evaluate.sh                              # evaluates openai/gpt-oss-20b + ilhamfp/Pasal-CrossRef-gpt-oss-20b
#   ADAPTER_ID=none bash competition/pasal_crossref/evaluate.sh              # evaluates untouched base openai/gpt-oss-20b
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_MODEL="${BASE_MODEL:-openai/gpt-oss-20b}"
ADAPTER_ID="${1:-${ADAPTER_ID:-ilhamfp/Pasal-CrossRef-gpt-oss-20b}}"
OUT_DIR="${OUT_DIR:-/tmp/pasal_gptoss/eval_out}"
SEEDS="${SEEDS:-42 43 44}"

export HF_HUB_DISABLE_TELEMETRY="1"
export HF_HUB_DISABLE_XET="1"
export TOKENIZERS_PARALLELISM="false"

ADAPTER_ARGS=()
if [[ -n "${ADAPTER_ID}" && "${ADAPTER_ID}" != "none" && "${ADAPTER_ID}" != "BASE" ]]; then
  ADAPTER_ARGS=(--adapter "${ADAPTER_ID}")
fi

# shellcheck disable=SC2086
python3 "${SCRIPT_DIR}/eval_repro.py" \
  --model "${BASE_MODEL}" \
  "${ADAPTER_ARGS[@]}" \
  --bench-repo "${BENCH_REPO:-ilhamfp/PasalCrossRef-Bench-2026}" \
  --splits test reserve firecrawl_live \
  --seeds ${SEEDS} \
  --batch-size "${BATCH_SIZE:-16}" \
  --max-new-tokens 2048 \
  --control-max-new-tokens 512 \
  --temperature 0.2 \
  --top-p 0.95 \
  --top-k 64 \
  --out-dir "${OUT_DIR}"
