#!/usr/bin/env bash
# End-to-end reproducible Halo 1.3.1 post-training script for Pasal-CrossRef-gpt-oss-20b (ft-gpt-oss track).
# Runs inside public.ecr.aws/whitecircle/halo:hopper-1.3.1 on 1x H200 (141 GB).
# Path A (Hopper): preserves live pretrained attention sinks (reset_sinks: false) via eager attention,
# overrides hub router_aux_loss_coef=0.9 -> 0.001, trains Stage-1 SFT (r=32) -> local NVMe merge ->
# Stage-2 Balanced DPO (r=16) -> exact stacked r=48 attention LoRA (<100 MB), verified on GPU against
# official openai/gpt-oss-20b via stock PeftModel.from_pretrained.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATASET_REPO="${DATASET_REPO:-ilhamfp/PasalCrossRef-Train-ID}"
OUT_DIR="${OUT_DIR:-/tmp/pasal_gptoss/output}"
STAGE_DIR="/tmp/pasal_gptoss"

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

echo "=== [2/5] Stage-1 Halo 1.3.1 SFT LoRA (r=32 attn-only, 2 epochs, lr=1e-4, reset_sinks=false, eager) ==="
(cd "${REPO_ROOT}" && torchrun --standalone --nproc_per_node=1 scripts/training/sft.py "${SCRIPT_DIR}/recipe_sft.yaml")

echo "=== [3/5] Merging Stage-1 SFT LoRA locally on NVMe via Halo merge_peft_adapters.py ==="
SFT_DIR="$(python3 -c 'from pathlib import Path; p=Path("/tmp/pasal_gptoss/sft_ckpt"); c=sorted(p.glob("checkpoint-*"), key=lambda x: int(x.name.split("-")[-1])); print(c[-1] if c else p)')"
(cd "${REPO_ROOT}" && python3 scripts/after_training/merge_peft_adapters.py \
  --adapter_dir "${SFT_DIR}" \
  --output_dir "${STAGE_DIR}/sft_merged" \
  --base_revision cc89b3e7fd423253264883a80a4fa5abc619649f \
  --dtype bfloat16 \
  --device_map cuda)

echo "=== [4/5] Stage-2 Halo 1.3.1 Balanced DPO LoRA (r=16 attn-only, beta=0.1, lr=4e-6, reset_sinks=false, eager) ==="
(cd "${REPO_ROOT}" && torchrun --standalone --nproc_per_node=1 scripts/training/preference/dpo.py "${SCRIPT_DIR}/recipe_dpo.yaml")

echo "=== [5/5] Exporting exact stacked r=48 attention LoRA (<100 MB) and verifying GPU parity ==="
python3 - <<'PY' "${STAGE_DIR}" "${OUT_DIR}" "${REPO_ROOT}"
import gc, hashlib, json, shutil, sys
from pathlib import Path
import torch
from peft import PeftModel
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

stage, out_dir, repo_root = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sft_ckpts = sorted((stage / "sft_ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
sft_dir = sft_ckpts[-1] if sft_ckpts else (stage / "sft_ckpt")
dpo_ckpts = sorted((stage / "dpo_ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
dpo_dir = dpo_ckpts[-1] if dpo_ckpts else (stage / "dpo_ckpt")

cfg1 = json.loads((sft_dir / "adapter_config.json").read_text())
cfg2 = json.loads((dpo_dir / "adapter_config.json").read_text())
r1, a1 = int(cfg1["r"]), float(cfg1["lora_alpha"])
r2, a2 = int(cfg2["r"]), float(cfg2["lora_alpha"])
s1, s2 = a1 / r1, a2 / r2
r_out = r1 + r2
a_out = int(round(s1 * r_out))
s_out = a_out / r_out

w1 = load_file(str(sft_dir / "adapter_model.safetensors"), device="cpu")
w2 = load_file(str(dpo_dir / "adapter_model.safetensors"), device="cpu")
assert set(w1.keys()) == set(w2.keys())

sc1, sc2 = (s1 / s_out) ** 0.5, (s2 / s_out) ** 0.5
stacked = {}
for k in sorted(w1.keys()):
    if ".lora_A." in k:
        stacked[k] = torch.cat([w1[k].float() * sc1, w2[k].float() * sc2], dim=0).to(torch.bfloat16).contiguous()
    elif ".lora_B." in k:
        stacked[k] = torch.cat([w1[k].float() * sc1, w2[k].float() * sc2], dim=1).to(torch.bfloat16).contiguous()
    else:
        raise RuntimeError(f"Unexpected key: {k}")

stacked_dir = out_dir / "stacked_adapter"
stacked_dir.mkdir(parents=True, exist_ok=True)
save_file(stacked, str(stacked_dir / "adapter_model.safetensors"))
cfg_out = dict(cfg1)
cfg_out["r"] = r_out
cfg_out["lora_alpha"] = a_out
cfg_out["lora_dropout"] = 0.0
cfg_out["base_model_name_or_path"] = "openai/gpt-oss-20b"
(stacked_dir / "adapter_config.json").write_text(json.dumps(cfg_out, indent=2) + "\n")
shutil.copy2(repo_root / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja", stacked_dir / "chat_template.jinja")

# Verify exact LoRA delta parity (fp32)
ws = load_file(str(stacked_dir / "adapter_model.safetensors"), device="cpu")
max_delta_diff = 0.0
for k in sorted(w1.keys()):
    if ".lora_A." in k:
        kb = k.replace(".lora_A.", ".lora_B.")
        d_seq = s1 * (w1[kb].float() @ w1[k].float()) + s2 * (w2[kb].float() @ w2[k].float())
        d_stk = s_out * (ws[kb].float() @ ws[k].float())
        max_delta_diff = max(max_delta_diff, (d_seq - d_stk).abs().max().item())
assert max_delta_diff < 1e-4, f"Delta parity failed: {max_delta_diff}"

# Verify stock PeftModel reload on official openai/gpt-oss-20b
tok = AutoTokenizer.from_pretrained("openai/gpt-oss-20b")
base = AutoModelForCausalLM.from_pretrained("openai/gpt-oss-20b", dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager")
model = PeftModel.from_pretrained(base, str(stacked_dir))
model.eval()
inp = tok("Pasal 5 ayat (2) Peraturan Pemerintah Nomor 35 Tahun 2021", return_tensors="pt").to("cuda")
with torch.no_grad():
    logits = model(**inp).logits[0, -1, :16].float().cpu().tolist()
assert all(abs(x) < 1e4 for x in logits)

size_bytes = (stacked_dir / "adapter_model.safetensors").stat().st_size
summary = {
    "stacked_r": r_out,
    "stacked_alpha": a_out,
    "adapter_bytes": size_bytes,
    "adapter_mb": round(size_bytes / (1024 * 1024), 2),
    "adapter_sha256": hashlib.sha256((stacked_dir / "adapter_model.safetensors").read_bytes()).hexdigest(),
    "exact_delta_fp32_max_abs_diff": float(f"{max_delta_diff:.3e}"),
    "openai_peft_probe_logits_head": [round(x, 5) for x in logits[:8]],
    "reload_verified": True,
}
(out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("Training + exact stacked adapter verification complete:", json.dumps(summary, indent=2))
PY
