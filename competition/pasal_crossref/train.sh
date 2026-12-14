#!/usr/bin/env bash
# End-to-end reproducible Halo 1.3.1 post-training script for Pasal-CrossRef-Nemotron-3.5-Lightning (ft-nemotron track).
# Runs inside public.ecr.aws/whitecircle/halo:hopper-1.3.1 on 1x H200 (141 GB, ep=1).
# Produces an exact stacked standard PEFT adapter (r=64, ~53 MB) that reloads in stock PeftModel.from_pretrained.
# Zero private credentials or databases required once datasets are public.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATASET_REPO="${DATASET_REPO:-ilhamfp/PasalCrossRef-Train-ID}"
OUT_DIR="${OUT_DIR:-/tmp/pasal-crossref-nemotron/output}"
STAGE_DIR="/tmp/pasal-crossref-nemotron"
BASE_MODEL="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"

# Clean stale checkpoints/merges before starting so every run is deterministic from scratch
rm -rf "${STAGE_DIR}/sft_ckpt" "${STAGE_DIR}/dpo_ckpt" "${STAGE_DIR}/sft_merged" "${STAGE_DIR}/stacked_adapter"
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

echo "=== [2/5] Stage-1 Halo 1.3.1 SFT LoRA (ep=1, grouped_gemm=true, r=32, 2 epochs, lr=1e-4, seed=42) ==="
torchrun --standalone --nproc_per_node=1 "${REPO_ROOT}/scripts/training/sft.py" "${SCRIPT_DIR}/recipe_sft.yaml"

echo "=== [3/5] Streaming NVMe merge of Stage-1 SFT for Stage-2 Halo DPO ==="
SFT_DIR="$(python3 -c 'from pathlib import Path; ckpts=sorted(Path("/tmp/pasal-crossref-nemotron/sft_ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1])); print(ckpts[-1] if ckpts else "/tmp/pasal-crossref-nemotron/sft_ckpt")')"
python3 "${REPO_ROOT}/scripts/after_training/merge_peft_adapters.py" \
  --adapter_dir "${SFT_DIR}" \
  --output_dir "${STAGE_DIR}/sft_merged" \
  --streaming

echo "=== [4/5] Stage-2 Halo 1.3.1 Balanced DPO LoRA (ep=1, grouped_gemm=true, r=32, beta=0.1, lr=4e-6, seed=42) ==="
torchrun --standalone --nproc_per_node=1 "${REPO_ROOT}/scripts/training/preference/dpo.py" "${SCRIPT_DIR}/recipe_dpo.yaml"

echo "=== [5/5] Exact mathematical stacking (r=32 + r=32 -> r=64) & stock PeftModel GPU reload check ==="
python3 - <<'PY' "${STAGE_DIR}" "${OUT_DIR}" "${BASE_MODEL}"
import hashlib, json, shutil, sys
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

stage, out_dir, base_id = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sckpts = sorted((stage / "sft_ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
sft_dir = sckpts[-1] if sckpts else (stage / "sft_ckpt")
dckpts = sorted((stage / "dpo_ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
dpo_dir = dckpts[-1] if dckpts else (stage / "dpo_ckpt")

sd1 = load_file(str(sft_dir / "adapter_model.safetensors"))
sd2 = load_file(str(dpo_dir / "adapter_model.safetensors"))
cfg1 = json.loads((sft_dir / "adapter_config.json").read_text())
cfg2 = json.loads((dpo_dir / "adapter_config.json").read_text())
assert set(sd1.keys()) == set(sd2.keys())
stacked = {}
for k in sorted(sd1.keys()):
    if ".lora_A." in k:
        stacked[k] = torch.cat([sd1[k], sd2[k]], dim=0).contiguous()
    elif ".lora_B." in k:
        stacked[k] = torch.cat([sd1[k], sd2[k]], dim=1).contiguous()
    else:
        raise ValueError(f"Unexpected key: {k}")

stacked_dir = out_dir / "stacked_adapter"
stacked_dir.mkdir(parents=True, exist_ok=True)
scfg = dict(cfg1)
scfg["base_model_name_or_path"] = base_id
scfg["r"] = int(cfg1["r"]) + int(cfg2["r"])
scfg["lora_alpha"] = int(cfg1["lora_alpha"]) + int(cfg2["lora_alpha"])
(stacked_dir / "adapter_config.json").write_text(json.dumps(scfg, indent=2) + "\n")
save_file(stacked, str(stacked_dir / "adapter_model.safetensors"))
for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "router_balancing_biases.pt"):
    if (dpo_dir / fn).exists():
        shutil.copy2(dpo_dir / fn, stacked_dir / fn)

tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=False)
base = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=False)
reloaded = PeftModel.from_pretrained(base, str(stacked_dir)).merge_and_unload()
reloaded.eval()
inp = tok("Pasal 5 ayat (2) Peraturan Pemerintah Nomor 35 Tahun 2021", return_tensors="pt").to("cuda")
with torch.no_grad():
    logits = reloaded(**inp).logits[0, -1, :16].float().cpu().tolist()
assert all(abs(x) < 1e4 for x in logits), f"Non-finite logits: {logits}"

summary = {
    "sft_adapter_sha256": hashlib.sha256((sft_dir / "adapter_model.safetensors").read_bytes()).hexdigest(),
    "dpo_adapter_sha256": hashlib.sha256((dpo_dir / "adapter_model.safetensors").read_bytes()).hexdigest(),
    "stacked_adapter_sha256": hashlib.sha256((stacked_dir / "adapter_model.safetensors").read_bytes()).hexdigest(),
    "stacked_adapter_mb": round((stacked_dir / "adapter_model.safetensors").stat().st_size / 1e6, 2),
    "reload_probe_logits_head": [round(x, 5) for x in logits[:8]],
    "reload_verified": True,
}
(out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("Training + exact stacked PEFT reload verification complete:", json.dumps(summary, indent=2))
PY
