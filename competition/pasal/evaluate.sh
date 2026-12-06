#!/usr/bin/env bash
set -euo pipefail

# Usage: bash competition/pasal/evaluate.sh [model ID] [seed ...]
model=${1:-${MODEL_ID:-ilhamfp/Pasal-Gemma-4-E4B-Evidence-v2}}
if (( $# > 0 )); then shift; fi
if (( $# )); then
    seeds=("$@")
else
    read -r -a seeds <<< "${SEEDS:-42 43 44}"
fi
seed_tag=$(IFS=-; echo "${seeds[*]}")
out=${OUT_DIR:-"pasal-results/${model##*/}-$seed_tag"}
python - "$model" "$out" "${seeds[@]}" <<'PY'
from pathlib import Path
import subprocess
import sys
import tempfile

from huggingface_hub import snapshot_download

model, output, *seeds = sys.argv[1:]
out = Path(output).resolve()
if out.exists():
    raise SystemExit(f"Output already exists: {out}. Set OUT_DIR to a new directory.")
with tempfile.TemporaryDirectory(prefix="pasal-benchmark-") as folder:
    snapshot_download(
        "ilhamfp/PasalBench-Evidence-ID-Fresh",
        repo_type="dataset",
        revision="02802e94f275fc32dae669e146cd0b31d89c5b0a",
        token=False,
        local_dir=folder,
    )
    subprocess.run(
        [sys.executable, str(Path(folder) / "evaluate.py"), "--model", model,
         "--seeds", *seeds, "--out", str(out)],
        check=True,
    )
print(f"Saved predictions, runtime and strict scores to {out}")
PY
