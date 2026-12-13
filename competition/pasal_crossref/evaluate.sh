#!/usr/bin/env bash
# Single-command 3-seed V3 evaluation for PasalCrossRef inside public.ecr.aws/whitecircle/halo:hopper-1.3.0.
# Evaluates all 495 post-cutoff 2026 items (test_gold 334 + reserve_gold 105 + firecrawl_live_2026 56) + 100 controls.
# Usage:
#   bash competition/pasal_crossref/evaluate.sh                                      # evaluates trained model
#   MODEL_ID=Qwen/Qwen3-4B-Instruct-2507 bash competition/pasal_crossref/evaluate.sh # evaluates untouched base model
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_ID="${1:-${MODEL_ID:-ilhamfp/Pasal-CrossRef-Qwen3-4B}}"
OUT_DIR="${OUT_DIR:-/tmp/pasal-crossref/eval_out}"
SEEDS="${SEEDS:-42 43 44}"

export HF_HUB_DISABLE_TELEMETRY="1"
export TOKENIZERS_PARALLELISM="false"

# shellcheck disable=SC2086
python3 "${SCRIPT_DIR}/eval_repro.py" \
  --model "${MODEL_ID}" \
  --bench-repo "${BENCH_REPO:-ilhamfp/PasalCrossRef-Bench-2026}" \
  --splits test reserve firecrawl_live \
  --seeds ${SEEDS} \
  --batch-size "${BATCH_SIZE:-32}" \
  --max-new-tokens 2048 \
  --temperature 0.2 \
  --top-p 0.95 \
  --top-k 64 \
  --out-dir "${OUT_DIR}"
