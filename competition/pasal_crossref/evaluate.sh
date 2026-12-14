#!/usr/bin/env bash
# Reproducible 3-seed evaluation across all 487 unseen 2026 Indonesian legislative articles + 100 controls.
# Evaluates ilhamfp/Pasal-CrossRef-Ministral-3-14B (Stage-1 SFT r=64 PEFT adapter, 488 MB BF16) by default;
# override with MODEL_ID=mistralai/Ministral-3-14B-Instruct-2512-BF16 to reproduce the untouched base model.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_ID="${1:-${MODEL_ID:-ilhamfp/Pasal-CrossRef-Ministral-3-14B}}"
OUT_DIR="${OUT_DIR:-/tmp/pasal_mistral/eval_out}"
SEEDS="${SEEDS:-42 43 44}"
BATCH_SIZE="${BATCH_SIZE:-32}"
BENCH_REPO="${BENCH_REPO:-ilhamfp/PasalCrossRef-Bench-2026}"

export TOKENIZERS_PARALLELISM="false"
export HF_HUB_DISABLE_TELEMETRY="1"
export HF_HUB_DISABLE_XET="1"

python3 "${SCRIPT_DIR}/eval_repro.py" \
  --model "${MODEL_ID}" \
  --bench-repo "${BENCH_REPO}" \
  --splits test reserve firecrawl_live \
  --seeds ${SEEDS} \
  --batch-size "${BATCH_SIZE}" \
  --max-new-tokens 2048 \
  --temperature 0.2 \
  --top-p 0.95 \
  --top-k 64 \
  --out-dir "${OUT_DIR}"
