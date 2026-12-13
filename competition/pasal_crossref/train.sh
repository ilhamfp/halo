#!/usr/bin/env bash
# End-to-end reproducible Halo 1.3.1 post-training script for Pasal-CrossRef-Ministral-3-14B (ft-mistral track).
# Runs inside public.ecr.aws/whitecircle/halo:hopper-1.3.1 on 1x H200 (141 GB).
#
# Default: reproduces the Gate-1 dev-selected champion (Stage-1 Halo 1.3.1 SFT LoRA, r=64, 2 epochs,
# strict language_model-only regex -> 560 tensors / 488 MB BF16, 0 Pixtral vision or tied embed/head tensors).
# Optional: set RUN_DPO_ABLATION=1 to also run Stage-2 local NVMe merge + Balanced DPO (r=32, 1 epoch, sdpa)
# + exact mathematical r=96 PEFT adapter stacking (verified DeltaW max_abs_diff = 1.863e-09 on GPU).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATASET_REPO="${DATASET_REPO:-ilhamfp/PasalCrossRef-Train-ID}"
OUT_DIR="${OUT_DIR:-/tmp/pasal_mistral/output}"
STAGE_DIR="/tmp/pasal_mistral"
RUN_DPO_ABLATION="${RUN_DPO_ABLATION:-0}"

rm -rf "${STAGE_DIR}/sft_ckpt" "${STAGE_DIR}/dpo_ckpt" "${STAGE_DIR}/sft_merged"
mkdir -p "${STAGE_DIR}" "${OUT_DIR}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export WANDB_DISABLED="true"
export TOKENIZERS_PARALLELISM="false"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export HF_HUB_DISABLE_TELEMETRY="1"
export HF_HUB_DISABLE_XET="1"

echo "=== [1/3] Downloading & SHA-256 verifying pinned V3 training datasets from ${DATASET_REPO} ==="
python3 - <<'PY' "${DATASET_REPO}" "${STAGE_DIR}"
import hashlib, json, os, requests, shutil, sys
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
    mode = "messages" if fn == "train_v3_5k.jsonl" else "prompt"
    rows = [json.loads(l) for l in dst.read_text(encoding="utf-8").splitlines() if l.strip()]
    missing_sys = sum(1 for r in rows if not r[mode] or r[mode][0].get("role") != "system")
    assert missing_sys == 0, f"{fn} has {missing_sys} rows without explicit system message"
    print(f"Verified {fn} ({len(rows)} rows, 0 missing system prompts, sha256={got[:16]}...)")
PY

echo "=== [2/3] Stage-1 Halo 1.3.1 SFT LoRA (Ministral-3-14B, r=64, 2 epochs, language_model regex) ==="
torchrun --standalone --nproc_per_node=1 "${REPO_ROOT}/scripts/training/sft.py" "${SCRIPT_DIR}/recipe_sft.yaml"

SFT_DIR="$(python3 -c '
from pathlib import Path
root = Path("/tmp/pasal_mistral/sft_ckpt")
ckpts = sorted(root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
d = ckpts[-1] if ckpts else root
if not (d / "adapter_model.safetensors").exists():
    d = root
print(d)
')"

echo "=== [3/3] Verifying strictly language_model-only adapter (560 tensors) & GPU reload ==="
python3 - <<'PY' "${SFT_DIR}" "${OUT_DIR}"
import hashlib, json, shutil, sys
from pathlib import Path
import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

sft_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
sd = load_file(str(sft_dir / "adapter_model.safetensors"))
bad = [k for k in sd if any(b in k for b in ("vision", "projector", "embed_tokens", "lm_head"))]
assert not bad, f"Unexpected keys: {bad[:8]}"
assert len(sd) == 560, f"Expected 560 language_model tensors, got {len(sd)}"

base_id = "mistralai/Ministral-3-14B-Instruct-2512-BF16"
tok = AutoTokenizer.from_pretrained(base_id)
base = Mistral3ForConditionalGeneration.from_pretrained(base_id, dtype=torch.bfloat16, device_map="cuda")
peft_m = PeftModel.from_pretrained(base, str(sft_dir))
peft_m.eval()
msgs = [
    {"role": "system", "content": "Anda adalah sistem ekstraksi rujukan hukum Indonesia."},
    {"role": "user", "content": "Pasal 5 ayat (2) Peraturan Pemerintah Nomor 35 Tahun 2021."},
]
txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
add_spec = not (tok.bos_token and txt.startswith(tok.bos_token))
inp = tok(txt, return_tensors="pt", add_special_tokens=add_spec).to("cuda")
with torch.no_grad():
    logits = peft_m(**inp).logits[0, -1, :16].float().cpu().tolist()
assert all(abs(x) < 1e4 for x in logits), f"Non-finite logits: {logits}"

champ_dir = out_dir / "adapter_r64"
champ_dir.mkdir(parents=True, exist_ok=True)
for fn in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
    if (sft_dir / fn).exists():
        shutil.copy2(sft_dir / fn, champ_dir / fn)
sha = hashlib.sha256((champ_dir / "adapter_model.safetensors").read_bytes()).hexdigest()
print(f"Verified champion r=64 adapter -> {champ_dir} (560 tensors, sha256={sha[:16]}...)")
PY

if [ "${RUN_DPO_ABLATION}" = "1" ]; then
  echo "=== [Optional Ablation] Stage-1 NVMe merge -> Stage-2 Balanced DPO (r=32) -> exact r=96 stack ==="
  python3 "${REPO_ROOT}/scripts/after_training/merge_peft_adapters.py" \
    --adapter_dir "${SFT_DIR}" \
    --output_dir "${STAGE_DIR}/sft_merged" \
    --dtype bf16 \
    --device_map cuda
  torchrun --standalone --nproc_per_node=1 "${REPO_ROOT}/scripts/training/preference/dpo.py" "${SCRIPT_DIR}/recipe_dpo.yaml"
  DPO_DIR="$(python3 -c '
from pathlib import Path
root = Path("/tmp/pasal_mistral/dpo_ckpt")
ckpts = sorted(root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
d = ckpts[-1] if ckpts else root
if not (d / "adapter_model.safetensors").exists():
    d = root
print(d)
')"
  python3 "${SCRIPT_DIR}/stack_lora_adapters.py" \
    --base-model "mistralai/Ministral-3-14B-Instruct-2512-BF16" \
    --sft-dir "${SFT_DIR}" \
    --dpo-dir "${DPO_DIR}" \
    --sft-merged-dir "${STAGE_DIR}/sft_merged" \
    --out-dir "${OUT_DIR}/stacked_r96"
fi
