#!/usr/bin/env bash
# End-to-end reproducible Halo 1.3.1 post-training script for Pasal-CrossRef-Gemma-4-E4B (ft-gemma + modal track).
# Runs inside public.ecr.aws/whitecircle/halo:hopper-1.3.1 on 1x H200 (141 GB).
# Stage-1 SFT LoRA (r=64) -> local NVMe merge -> Stage-2 Balanced DPO LoRA (r=32) -> exact stacked r=96 PEFT adapter.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${REPO_ROOT:-}" ]]; then
    :
elif [[ -f "${SCRIPT_DIR}/../../scripts/training/sft.py" ]]; then
    REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
elif [[ -f "/workspace/scripts/training/sft.py" ]]; then
    REPO_ROOT="/workspace"
elif [[ -f "$(pwd)/scripts/training/sft.py" ]]; then
    REPO_ROOT="$(pwd)"
else
    echo "ERROR: Could not locate Halo scripts/training/sft.py (set REPO_ROOT=/path/to/halo)" >&2
    exit 1
fi
DATASET_REPO="${DATASET_REPO:-ilhamfp/PasalCrossRef-Train-ID}"
OUT_DIR="${OUT_DIR:-/tmp/pasal-crossref/output}"
STAGE_DIR="/tmp/pasal-crossref"

rm -rf "${STAGE_DIR}/sft_ckpt" "${STAGE_DIR}/dpo_ckpt" "${STAGE_DIR}/sft_merged"
mkdir -p "${STAGE_DIR}" "${OUT_DIR}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export WANDB_DISABLED="true"
export TOKENIZERS_PARALLELISM="false"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export HF_HUB_DISABLE_TELEMETRY="1"
export HF_HUB_DISABLE_XET="1"

echo "=== [1/5] Downloading & SHA-256 verifying pinned V3 training datasets from ${DATASET_REPO} ==="
python3 - <<'PY' "${DATASET_REPO}" "${STAGE_DIR}"
import hashlib, os, requests, shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

repo, stage = sys.argv[1], Path(sys.argv[2])
expected = {
    "train_v3_5k.jsonl": "665f32bb82921b2de5e4b03379211c793299a773dfd253674ab2dd38a6c4f407",
    "dpo_pairs_v3.jsonl": "5a1216baa1e1dc62765928500d9ef2bf645296ea12350f1c006b6b2427628aa4",
}
tok_h = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get("HF_TOKEN") else {}
for fn, exp_sha in expected.items():
    dst = stage / fn
    try:
        src = hf_hub_download(repo_id=repo, filename=fn, repo_type="dataset")
        shutil.copy2(src, dst)
    except Exception:
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{fn}"
        with requests.get(url, headers=tok_h, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(dst, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
    got = hashlib.sha256(dst.read_bytes()).hexdigest()
    assert got == exp_sha, f"SHA-256 mismatch on {fn}: expected {exp_sha}, got {got}"
    print(f"Verified {fn} -> {dst} (sha256={got[:16]}...)")
PY

echo "=== [2/5] Stage-1 Halo 1.3.1 SFT LoRA on google/gemma-4-E4B-it (r=64, 2 epochs, lr=1e-4, sdpa, seed=42) ==="
torchrun --standalone --nproc_per_node=1 "${REPO_ROOT}/scripts/training/sft.py" "${SCRIPT_DIR}/recipe_sft.yaml" --report_to=none

echo "=== [3/5] Merging Stage-1 SFT LoRA locally on NVMe for Stage-2 Halo Balanced DPO ==="
SFT_DIR="$(python3 -c '
from pathlib import Path
ckpts = sorted(Path("/tmp/pasal-crossref/sft_ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
d = ckpts[-1] if ckpts else Path("/tmp/pasal-crossref/sft_ckpt")
assert (d / "adapter_model.safetensors").exists(), f"Missing SFT adapter in {d}"
print(d)
')"
mkdir -p "${OUT_DIR}/sft_adapter"
for fn in adapter_config.json adapter_model.safetensors trainer_state.json; do
    [[ -f "${SFT_DIR}/${fn}" ]] && cp "${SFT_DIR}/${fn}" "${OUT_DIR}/sft_adapter/${fn}"
done

python3 "${REPO_ROOT}/scripts/after_training/merge_peft_adapters.py" \
    --adapter_dir "${SFT_DIR}" \
    --output_dir "${STAGE_DIR}/sft_merged" \
    --dtype bfloat16

echo "=== [4/5] Stage-2 Halo 1.3.1 Balanced DPO LoRA (r=32, beta=0.1, lr=4e-6, 1 epoch, sdpa, seed=42) ==="
torchrun --standalone --nproc_per_node=1 "${REPO_ROOT}/scripts/training/preference/dpo.py" "${SCRIPT_DIR}/recipe_dpo.yaml" --report_to=none

echo "=== [5/5] Mathematically stacking Stage-1 (r=64) + Stage-2 (r=32) -> exact r=96 PEFT adapter & verifying on GPU ==="
DPO_DIR="$(python3 -c '
from pathlib import Path
ckpts = sorted(Path("/tmp/pasal-crossref/dpo_ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
d = ckpts[-1] if ckpts else Path("/tmp/pasal-crossref/dpo_ckpt")
assert (d / "adapter_model.safetensors").exists(), f"Missing DPO adapter in {d}"
print(d)
')"
mkdir -p "${OUT_DIR}/dpo_adapter"
for fn in adapter_config.json adapter_model.safetensors trainer_state.json; do
    [[ -f "${DPO_DIR}/${fn}" ]] && cp "${DPO_DIR}/${fn}" "${OUT_DIR}/dpo_adapter/${fn}"
done

python3 "${SCRIPT_DIR}/stack_lora_adapters.py" \
    --sft-dir "${SFT_DIR}" \
    --dpo-dir "${DPO_DIR}" \
    --sft-merged-dir "${STAGE_DIR}/sft_merged" \
    --out-dir "${OUT_DIR}/stacked_adapter" \
    --base-model "google/gemma-4-E4B-it" \
    --dtype bfloat16 \
    --verify-gpu

echo "Training + exact stacked r=96 LoRA GPU verification complete: ${OUT_DIR}/stacked_adapter"
