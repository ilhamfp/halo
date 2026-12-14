#!/usr/bin/env bash
# End-to-end reproducible Halo 1.3.1 3-stage post-training script for Pasal-CrossRef-Qwen3-4B-GRPO (ft-hf track).
# Stage 1: Halo SFT LoRA (r=64, 2 ep, lr=1e-4) on train_v3_5k.jsonl (5,455 <=2024 rows)
# Stage 2: Halo Zero-Skew DPO LoRA (r=32, 1 ep, lr=4e-6, beta=0.1) on dpo_pairs_v3.jsonl (690 balanced <=2024 pairs)
# Stage 3: Halo Verifiable + White Circle Offline GRPO LoRA (r=32, 1.5 ep, lr=1.5e-5, kl_beta=0.05, dapo, quantile_norm)
#          on grpo_train_v2_clean.jsonl (200 zero-noise K=8 groups = 1,600 completions)
# Runs inside public.ecr.aws/whitecircle/halo:hopper-1.3.1 on 1x H200 (141 GB).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATASET_REPO="${DATASET_REPO:-ilhamfp/PasalCrossRef-Train-ID}"
GRPO_DATASET_REPO="${GRPO_DATASET_REPO:-ilhamfp/PasalCrossRef-GRPO-Train-ID}"
OUT_DIR="${OUT_DIR:-/tmp/pasal-crossref/output}"
STAGE_DIR="/tmp/pasal-crossref"

rm -rf "${STAGE_DIR}/sft_ckpt" "${STAGE_DIR}/dpo_ckpt" "${STAGE_DIR}/grpo_ckpt" \
       "${STAGE_DIR}/sft_merged" "${STAGE_DIR}/dpo_merged"
mkdir -p "${STAGE_DIR}" "${OUT_DIR}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export WANDB_DISABLED="true"
export TOKENIZERS_PARALLELISM="false"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export HF_HUB_DISABLE_TELEMETRY="1"
export HF_HUB_DISABLE_XET="1"

echo "=== [1/7] Downloading & SHA-256 verifying pinned V3 SFT/DPO + Stage-3 GRPO datasets ==="
python3 - <<'PY' "${DATASET_REPO}" "${GRPO_DATASET_REPO}" "${STAGE_DIR}"
import hashlib, os, requests, shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

base_repo, grpo_repo, stage = sys.argv[1], sys.argv[2], Path(sys.argv[3])
expected = [
    (base_repo, "train_v3_5k.jsonl", "665f32bb82921b2de5e4b03379211c793299a773dfd253674ab2dd38a6c4f407"),
    (base_repo, "dpo_pairs_v3.jsonl", "5a1216baa1e1dc62765928500d9ef2bf645296ea12350f1c006b6b2427628aa4"),
    (grpo_repo, "grpo_train_v2_clean.jsonl", "5a68ff150588bde3d2d4df85b5a3023ce049cce994f31d8b9dbe2d892f4dc5c0"),
]
tok_h = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get("HF_TOKEN") else {}
for repo, fn, exp_sha in expected:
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
    print(f"Verified {repo}/{fn} -> {dst} (sha256={got[:16]}...)")
PY

echo "=== [2/7] Stage-1 Halo 1.3.1 SFT LoRA (r=64, 2 epochs, lr=1e-4, seed=42) ==="
torchrun --standalone --nproc_per_node=1 "${REPO_ROOT}/scripts/training/sft.py" "${SCRIPT_DIR}/recipe_sft.yaml" --report_to=none

echo "=== [3/7] Merging Stage-1 SFT LoRA for Stage-2 Halo DPO ==="
python3 - <<'PY' "${STAGE_DIR}" "${OUT_DIR}"
import shutil, sys, time
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

stage, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
ckpts = sorted((stage / "sft_ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
sft_dir = ckpts[-1] if ckpts else (stage / "sft_ckpt")
assert (sft_dir / "adapter_model.safetensors").exists(), f"Missing SFT adapter in {sft_dir}"

sft_archive = out_dir / "sft_adapter"
sft_archive.mkdir(parents=True, exist_ok=True)
for fn in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
    if (sft_dir / fn).exists():
        shutil.copy2(sft_dir / fn, sft_archive / fn)

t0 = time.time()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", dtype=torch.bfloat16, device_map="cpu")
merged = PeftModel.from_pretrained(base, str(sft_dir)).merge_and_unload()
merged_dir = stage / "sft_merged"
merged.save_pretrained(merged_dir)
tok.save_pretrained(merged_dir)
print(f"Saved Stage-1 merged model to {merged_dir} in {time.time()-t0:.1f}s")
PY

echo "=== [4/7] Stage-2 Halo 1.3.1 Zero-Skew DPO LoRA (r=32, beta=0.1, lr=4e-6, 1 epoch, seed=42) ==="
torchrun --standalone --nproc_per_node=1 "${REPO_ROOT}/scripts/training/preference/dpo.py" "${SCRIPT_DIR}/recipe_dpo.yaml" --report_to=none

echo "=== [5/7] Merging Stage-2 DPO LoRA for Stage-3 Halo Offline GRPO ==="
python3 - <<'PY' "${STAGE_DIR}" "${OUT_DIR}"
import shutil, sys, time
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

stage, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
ckpts = sorted((stage / "dpo_ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
dpo_dir = ckpts[-1] if ckpts else (stage / "dpo_ckpt")
assert (dpo_dir / "adapter_model.safetensors").exists(), f"Missing DPO adapter in {dpo_dir}"

dpo_archive = out_dir / "dpo_adapter"
dpo_archive.mkdir(parents=True, exist_ok=True)
for fn in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
    if (dpo_dir / fn).exists():
        shutil.copy2(dpo_dir / fn, dpo_archive / fn)

t0 = time.time()
tok = AutoTokenizer.from_pretrained(str(stage / "sft_merged"))
sft_m = AutoModelForCausalLM.from_pretrained(str(stage / "sft_merged"), dtype=torch.bfloat16, device_map="cuda")
merged = PeftModel.from_pretrained(sft_m, str(dpo_dir)).merge_and_unload()
dpo_merged = stage / "dpo_merged"
merged.save_pretrained(dpo_merged)
tok.save_pretrained(dpo_merged)
print(f"Saved Stage-2 merged model to {dpo_merged} in {time.time()-t0:.1f}s")
PY

echo "=== [6/7] Stage-3 Halo 1.3.1 Verifiable + White Circle Offline GRPO (r=32, kl_beta=0.05, lr=1.5e-5, 1.5 epochs) ==="
torchrun --standalone --nproc_per_node=1 "${REPO_ROOT}/scripts/training/grpo/offline.py" "${SCRIPT_DIR}/recipe_grpo.yaml" --report_to=none

echo "=== [7/7] Merging final Stage-3 GRPO model and verifying GPU reload ==="
python3 - <<'PY' "${STAGE_DIR}" "${OUT_DIR}"
import hashlib, json, shutil, sys
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

stage, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
ckpts = sorted((stage / "grpo_ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
grpo_dir = ckpts[-1] if ckpts else (stage / "grpo_ckpt")
assert (grpo_dir / "adapter_model.safetensors").exists(), f"Missing GRPO adapter in {grpo_dir}"

grpo_archive = out_dir / "grpo_adapter"
grpo_archive.mkdir(parents=True, exist_ok=True)
for fn in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
    if (grpo_dir / fn).exists():
        shutil.copy2(grpo_dir / fn, grpo_archive / fn)

tok = AutoTokenizer.from_pretrained(str(stage / "dpo_merged"))
dpo_m = AutoModelForCausalLM.from_pretrained(str(stage / "dpo_merged"), dtype=torch.bfloat16, device_map="cuda")
final_m = PeftModel.from_pretrained(dpo_m, str(grpo_dir)).merge_and_unload()
final_m.eval()

merged_out = out_dir / "merged_model"
final_m.save_pretrained(merged_out)
tok.save_pretrained(merged_out)

del final_m, dpo_m
torch.cuda.empty_cache()
reloaded = AutoModelForCausalLM.from_pretrained(str(merged_out), dtype=torch.bfloat16, device_map="cuda")
reloaded.eval()
inp = tok("Pasal 5 ayat (2) Peraturan Pemerintah Nomor 35 Tahun 2021", return_tensors="pt").to("cuda")
with torch.no_grad():
    logits = reloaded(**inp).logits[0, -1, :16].float().cpu().tolist()

summary = {
    "sft_adapter_sha256": hashlib.sha256((out_dir / "sft_adapter/adapter_model.safetensors").read_bytes()).hexdigest(),
    "dpo_adapter_sha256": hashlib.sha256((out_dir / "dpo_adapter/adapter_model.safetensors").read_bytes()).hexdigest(),
    "grpo_adapter_sha256": hashlib.sha256((out_dir / "grpo_adapter/adapter_model.safetensors").read_bytes()).hexdigest(),
    "merged_model_dir": str(merged_out),
    "reload_probe_logits_head": [round(x, 5) for x in logits[:8]],
    "reload_verified": all(abs(x) < 1e4 for x in logits),
}
(out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("3-stage SFT + DPO + Verifiable/White Circle GRPO training complete:", json.dumps(summary, indent=2))
PY
