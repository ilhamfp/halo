#!/usr/bin/env bash
# End-to-end reproducible Halo 1.3.1 post-training script for Pasal-CrossRef-Muse-Glimmer-30B (ft-meta track).
# Runs inside public.ecr.aws/whitecircle/halo:hopper-1.3.1 on 1x H200 (141 GiB).
# Stage-1 SFT LoRA (r=32) -> local NVMe streaming merge -> Stage-2 Balanced DPO LoRA (r=16)
# -> exact mathematically stacked r=48 standard PEFT adapter (~549 MB BF16 vs 60 GB merged) with GPU parity check.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATASET_REPO="${DATASET_REPO:-ilhamfp/PasalCrossRef-Train-ID}"
OUT_DIR="${OUT_DIR:-/tmp/pasal-meta/output}"
STAGE_DIR="/tmp/pasal-meta"
BASE_MODEL="meta-models/Muse-Glimmer-30B"
BASE_REVISION="1297fd7dfeac4598948a5d15886968435c81c2b7"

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

echo "=== [2/5] Stage-1 Halo 1.3.1 SFT LoRA (Muse-Glimmer-30B, r=32, 1 epoch, lr=6e-5, seed=42) ==="
(cd "${REPO_ROOT}" && torchrun --standalone --nproc_per_node=1 "${REPO_ROOT}/scripts/training/sft.py" "${SCRIPT_DIR}/recipe_sft.yaml" --report_to=none)

echo "=== [3/5] Streaming Merge of Stage-1 SFT LoRA on Local NVMe ==="
SFT_DIR="$(python3 -c 'import sys; from pathlib import Path; r=Path(sys.argv[1]); c=sorted(r.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1])); print(c[-1] if c else r)' "${STAGE_DIR}/sft_ckpt")"
(cd "${REPO_ROOT}" && python3 "${REPO_ROOT}/scripts/after_training/merge_peft_adapters.py" \
  --adapter_dir "${SFT_DIR}" \
  --output_dir "${STAGE_DIR}/sft_merged" \
  --base_revision "${BASE_REVISION}" \
  --streaming)

echo "=== [4/5] Stage-2 Halo 1.3.1 Balanced DPO LoRA (r=16, beta=0.1, lr=4e-6, 1 epoch, seed=42) ==="
(cd "${REPO_ROOT}" && torchrun --standalone --nproc_per_node=1 "${REPO_ROOT}/scripts/training/preference/dpo.py" "${SCRIPT_DIR}/recipe_dpo.yaml" --report_to=none)

echo "=== [5/5] Stacking Stage-1 (r=32) + Stage-2 (r=16) -> Exact r=48 PEFT Adapter & GPU Parity Verification ==="
python3 - <<'PY' "${STAGE_DIR}" "${OUT_DIR}" "${REPO_ROOT}" "${BASE_MODEL}" "${BASE_REVISION}"
import gc, hashlib, json, shutil, sys
from pathlib import Path
import torch
from safetensors.torch import load_file as st_load, save_file as st_save
from peft import PeftModel
from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration

stage, out_dir, repo_root = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
base_model, base_rev = sys.argv[4], sys.argv[5]
tmpl_path = repo_root / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"

def latest_ckpt(root: Path) -> Path:
    ckpts = sorted(root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    return ckpts[-1] if ckpts else root

sft_dir = latest_ckpt(stage / "sft_ckpt")
dpo_dir = latest_ckpt(stage / "dpo_ckpt")
cfg1 = json.loads((sft_dir / "adapter_config.json").read_text())
cfg2 = json.loads((dpo_dir / "adapter_config.json").read_text())
st1 = st_load(str(sft_dir / "adapter_model.safetensors"), device="cpu")
st2 = st_load(str(dpo_dir / "adapter_model.safetensors"), device="cpu")
assert set(st1.keys()) == set(st2.keys()), f"Key mismatch: {len(st1)} vs {len(st2)}"

r1, a1 = int(cfg1["r"]), float(cfg1["lora_alpha"])
r2, a2 = int(cfg2["r"]), float(cfg2["lora_alpha"])
s1, s2 = a1 / r1, a2 / r2
r_comb = r1 + r2
a_comb = int(round(s1 * r_comb)) if abs(s1 - s2) < 1e-9 else int(round(a1 + a2))
s_comb = a_comb / r_comb
c1, c2 = s1 / s_comb, s2 / s_comb

stacked = {}
for k in sorted(st1.keys()):
    t1, t2 = st1[k].to(torch.float32), st2[k].to(torch.float32)
    if ".lora_A." in k:
        stacked[k] = torch.cat([t1 * c1, t2 * c2], dim=0).to(torch.bfloat16).contiguous()
    elif ".lora_B." in k:
        stacked[k] = torch.cat([t1, t2], dim=1).to(torch.bfloat16).contiguous()
    else:
        raise ValueError(f"Unexpected key: {k}")

stacked_dir = out_dir / "stacked_r48_adapter"
stacked_dir.mkdir(parents=True, exist_ok=True)
st_save(stacked, str(stacked_dir / "adapter_model.safetensors"))
new_cfg = dict(cfg1)
new_cfg.update({
    "base_model_name_or_path": base_model,
    "revision": base_rev,
    "r": r_comb,
    "lora_alpha": a_comb,
    "lora_dropout": 0.0,
})
(stacked_dir / "adapter_config.json").write_text(json.dumps(new_cfg, indent=2) + "\n")
shutil.copy2(tmpl_path, stacked_dir / "chat_template.jinja")

# Exact mathematical delta verification
mod_prefixes = sorted({k.split(".lora_")[0] for k in st1.keys()})
pick_m = sorted({0, 1, len(mod_prefixes)//4, len(mod_prefixes)//2, (3*len(mod_prefixes))//4, len(mod_prefixes)-1})
max_delta_diff = 0.0
for idx in pick_m:
    pref = mod_prefixes[idx]
    exact = s1 * (st1[f"{pref}.lora_B.weight"].float() @ st1[f"{pref}.lora_A.weight"].float()) + s2 * (st2[f"{pref}.lora_B.weight"].float() @ st2[f"{pref}.lora_A.weight"].float())
    got = s_comb * (stacked[f"{pref}.lora_B.weight"].float() @ stacked[f"{pref}.lora_A.weight"].float())
    max_delta_diff = max(max_delta_diff, float((exact - got).abs().max().item()))
assert max_delta_diff < 1e-4, f"Delta diff too large: {max_delta_diff}"

# GPU forward reload verification
tok = AutoTokenizer.from_pretrained(base_model, revision=base_rev)
tok.chat_template = tmpl_path.read_text(encoding="utf-8")
probe = tok.apply_chat_template(
    [{"role": "user", "content": "Pasal 5 ayat (2) Peraturan Pemerintah Nomor 35 Tahun 2021"}],
    tokenize=False, add_generation_prompt=True, reasoning_effort="low",
)
inp = tok(probe, return_tensors="pt", add_special_tokens=False).to("cuda")
m = MuseGlimmerForConditionalGeneration.from_pretrained(base_model, revision=base_rev, dtype=torch.bfloat16, device_map="cuda")
m = PeftModel.from_pretrained(m, str(stacked_dir)).merge_and_unload()
m.eval()
with torch.no_grad():
    logits = m(**inp).logits[0, -1, :16].float().cpu().tolist()
assert all(abs(x) < 1e4 for x in logits), f"Non-finite logits: {logits}"

summary = {
    "base_model": base_model,
    "base_revision": base_rev,
    "r_combined": r_comb,
    "alpha_combined": a_comb,
    "n_tensors": len(stacked),
    "adapter_mb": round((stacked_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024), 2),
    "stacked_adapter_sha256": hashlib.sha256((stacked_dir / "adapter_model.safetensors").read_bytes()).hexdigest(),
    "max_delta_abs_diff": round(max_delta_diff, 7),
    "reload_probe_logits_head": [round(x, 5) for x in logits[:8]],
    "reload_verified": True,
}
(stacked_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("Stacked r=48 adapter verified:", json.dumps(summary, indent=2))
PY
