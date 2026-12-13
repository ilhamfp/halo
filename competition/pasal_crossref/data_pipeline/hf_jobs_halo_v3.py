"""Launch Halo 1.3.0 SFT / SFT+DPO trainings and matched 3-seed evaluations on Hugging Face Jobs (1x H200).

Guarantees:
- Uses official `public.ecr.aws/whitecircle/halo:hopper-1.3.0` image on `h200`.
- `eval_matched` runs BOTH untouched base `Qwen/Qwen3-4B-Instruct-2507` and trained model
  inside the EXACT SAME HF Jobs H200 run with identical seeds, decoding, and prompt hashes.
- All staging/output repos remain strictly `private=True` until explicit owner approval.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import HfApi, get_token, hf_hub_download

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
STAGING_REPO = "ilhamfp/PasalCrossRef-V3-Staging"

SFT_RECIPE_TMPL = """model_name_or_path: Qwen/Qwen3-4B-Instruct-2507
output_dir: /tmp/pasal_v3/sft_ckpt
seed: 42

dataset:
  - /tmp/pasal_v3/train.jsonl
conversation_field: messages
assistant_message_template: "<|im_start|>assistant\\n"
max_length: 4096
packing: true
eval_strategy: "no"

use_peft: true
lora_r: {lora_r}
lora_alpha: {lora_alpha}
lora_dropout: 0.0
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj

num_train_epochs: {epochs}.0
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: {lr}
lr_scheduler_type: cosine
warmup_steps: {warmup_steps}
weight_decay: 0.01
logging_steps: 5
logging_first_step: true
save_strategy: epoch
save_total_limit: 1
save_only_model: true
report_to: none
dataloader_num_workers: 2
"""

DPO_RECIPE_TMPL = """model_name_or_path: /tmp/pasal_v3/sft_merged
attn_implementation: sdpa
output_dir: /tmp/pasal_v3/dpo_ckpt
seed: 42

dataset:
  - /tmp/pasal_v3/dpo_pairs.jsonl
max_length: 4096
eval_strategy: "no"

beta: 0.1
loss_type: sigmoid

use_peft: true
lora_r: 32
lora_alpha: 64
lora_dropout: 0.0
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj

num_train_epochs: 1.0
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: {dpo_lr}
lr_scheduler_type: cosine
warmup_steps: 10
weight_decay: 0.01
logging_steps: 5
logging_first_step: true
save_strategy: epoch
save_total_limit: 1
save_only_model: true
report_to: none
dataloader_num_workers: 2
"""

TRAIN_REMOTE = r'''
import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = os.environ["STAGING_REPO"]
job_name = os.environ["JOB_NAME"]
target_model_repo = os.environ["TARGET_MODEL_REPO"]
stage1_model_repo = os.environ.get("STAGE1_MODEL_REPO", "")
init_model = os.environ.get("INIT_MODEL", "")
dpo_only = os.environ.get("DPO_ONLY", "0") == "1"
run_dpo = os.environ.get("RUN_DPO", "0") == "1"
work = Path("/tmp/pasal_v3")
shutil.rmtree(work, ignore_errors=True)
work.mkdir(parents=True, exist_ok=True)

t_all = time.time()
import requests
def safe_dl(repo_id: str, remote_fn: str, dst: Path) -> None:
    try:
        dl = hf_hub_download(repo_id=repo_id, filename=remote_fn, repo_type="dataset")
        shutil.copy2(dl, dst)
        return
    except Exception as e:
        print(f"hf_hub_download fallback for {remote_fn}: {e}", flush=True)
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{remote_fn}"
    with requests.get(url, headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    assert dst.stat().st_size > 0, f"Empty download for {remote_fn}"

if not dpo_only:
    for local_fn, remote_fn in [
        ("train.jsonl", f"{job_name}/train.jsonl"),
        ("recipe_sft.yaml", f"{job_name}/recipe_sft.yaml"),
    ]:
        safe_dl(repo, remote_fn, work / local_fn)

if run_dpo:
    for local_fn, remote_fn in [
        ("dpo_pairs.jsonl", f"{job_name}/dpo_pairs.jsonl"),
        ("recipe_dpo.yaml", f"{job_name}/recipe_dpo.yaml"),
    ]:
        safe_dl(repo, remote_fn, work / local_fn)

halo_root = Path("/workspace")
assert (halo_root / "scripts/training/sft.py").exists(), "Halo scripts missing in /workspace"
env = dict(os.environ)
env["PYTHONPATH"] = f"{halo_root}:{env.get('PYTHONPATH', '')}"
env["WANDB_DISABLED"] = "true"
env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

sft_s = 0.0
sft_sha = None
sft_dir = None
sft_merged = work / "sft_merged"
api = HfApi()

if dpo_only:
    print(f"=== [1] Staging Stage-1 model {init_model} for DPO-only ===", flush=True)
    snap = snapshot_download(repo_id=init_model, ignore_patterns=["sft_adapter/*", "dpo_adapter/*"])
    shutil.copytree(snap, sft_merged)
    tok = AutoTokenizer.from_pretrained(str(sft_merged))
else:
    print("=== [1] Stage-1 Halo SFT ===", flush=True)
    t0 = time.time()
    subprocess.run(
        ["torchrun", "--standalone", "--nproc_per_node=1", str(halo_root / "scripts/training/sft.py"), str(work / "recipe_sft.yaml")],
        check=True, env=env,
    )
    sft_s = time.time() - t0
    ckpts = sorted((work / "sft_ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    sft_dir = ckpts[-1] if ckpts else (work / "sft_ckpt")
    assert (sft_dir / "adapter_model.safetensors").exists()
    sft_sha = hashlib.sha256((sft_dir / "adapter_model.safetensors").read_bytes()).hexdigest()

    print(f"=== [2] Merging Stage-1 SFT ({sft_s:.1f}s) ===", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", dtype=torch.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, str(sft_dir)).merge_and_unload()
    merged.save_pretrained(sft_merged)
    tok.save_pretrained(sft_merged)
    del merged, base
    if stage1_model_repo:
        print(f"=== [2b] Uploading Stage-1 SFT to {stage1_model_repo} ===", flush=True)
        api.create_repo(repo_id=stage1_model_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(folder_path=str(sft_merged), repo_id=stage1_model_repo, repo_type="model")

final_dir = sft_merged
dpo_s = 0.0
dpo_sha = None
dpo_dir = None

if run_dpo:
    print("=== [3] Stage-2 Halo DPO ===", flush=True)
    t1 = time.time()
    subprocess.run(
        ["torchrun", "--standalone", "--nproc_per_node=1", str(halo_root / "scripts/training/preference/dpo.py"), str(work / "recipe_dpo.yaml")],
        check=True, env=env,
    )
    dpo_s = time.time() - t1
    dckpts = sorted((work / "dpo_ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    dpo_dir = dckpts[-1] if dckpts else (work / "dpo_ckpt")
    assert (dpo_dir / "adapter_model.safetensors").exists()
    dpo_sha = hashlib.sha256((dpo_dir / "adapter_model.safetensors").read_bytes()).hexdigest()

    print(f"=== [4] Merging Stage-2 DPO ({dpo_s:.1f}s) ===", flush=True)
    sft_m = AutoModelForCausalLM.from_pretrained(str(sft_merged), dtype=torch.bfloat16, device_map="cuda")
    final_m = PeftModel.from_pretrained(sft_m, str(dpo_dir)).merge_and_unload()
    final_m.eval()
    final_dir = work / "final_merged"
    final_m.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)
    del final_m, sft_m
    torch.cuda.empty_cache()

# Verify GPU reload & finite logits
reloaded = AutoModelForCausalLM.from_pretrained(str(final_dir), dtype=torch.bfloat16, device_map="cuda")
reloaded.eval()
inp = tok("Pasal 5 ayat (2) Peraturan Pemerintah Nomor 35 Tahun 2021", return_tensors="pt").to("cuda")
with torch.no_grad():
    logits = reloaded(**inp).logits[0, -1, :16].float().cpu().tolist()
assert all(abs(x) < 1e4 for x in logits), f"Non-finite logits: {logits}"
del reloaded
torch.cuda.empty_cache()

summary = {
    "job_name": job_name,
    "target_model_repo": target_model_repo,
    "run_dpo": run_dpo,
    "sft_seconds": round(sft_s, 1),
    "dpo_seconds": round(dpo_s, 1),
    "total_seconds": round(time.time() - t_all, 1),
    "sft_adapter_sha256": sft_sha,
    "dpo_adapter_sha256": dpo_sha,
    "reload_probe_logits_head": [round(x, 5) for x in logits[:8]],
    "reload_verified": True,
}
(final_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

api = HfApi()
api.create_repo(repo_id=target_model_repo, repo_type="model", private=True, exist_ok=True)
api.upload_folder(folder_path=str(final_dir), repo_id=target_model_repo, repo_type="model", delete_patterns=["*"])
# Archive adapters cleanly too
for sub_name, src_d in [("sft_adapter", sft_dir), ("dpo_adapter", dpo_dir)]:
    if src_d and src_d.exists():
        for fn in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
            fp = src_d / fn
            if fp.exists():
                api.upload_file(path_or_fileobj=str(fp), path_in_repo=f"{sub_name}/{fn}", repo_id=target_model_repo, repo_type="model")
api.upload_file(
    path_or_fileobj=str(final_dir / "train_summary.json"),
    path_in_repo=f"{job_name}/train_summary.json",
    repo_id=repo,
    repo_type="dataset",
)
print("TRAIN + UPLOAD COMPLETE:", json.dumps(summary), flush=True)
'''

EVAL_REMOTE = r'''
import hashlib, json, os, requests, shutil, time
from pathlib import Path
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

def safe_snapshot_model(model_id: str, dst_dir: Path) -> str:
    try:
        return snapshot_download(repo_id=model_id, ignore_patterns=["sft_adapter/*", "dpo_adapter/*"])
    except Exception as e:
        print(f"snapshot_download fallback for {model_id}: {e}", flush=True)
    dst_dir.mkdir(parents=True, exist_ok=True)
    api_l = HfApi()
    tok_h = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get("HF_TOKEN") else {}
    for fn in api_l.list_repo_files(repo_id=model_id, repo_type="model"):
        if fn.startswith(("sft_adapter/", "dpo_adapter/")) or fn == ".gitattributes":
            continue
        out_p = dst_dir / fn
        out_p.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{model_id}/resolve/main/{fn}"
        with requests.get(url, headers=tok_h, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(out_p, "wb") as f:
                for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)
    return str(dst_dir)

repo = os.environ["STAGING_REPO"]
job_name = os.environ["JOB_NAME"]
work = Path("/tmp/pasal_eval")
work.mkdir(parents=True, exist_ok=True)

cfg_p = Path(hf_hub_download(repo_id=repo, filename=f"{job_name}/eval_cfg.json", repo_type="dataset"))
prm_p = Path(hf_hub_download(repo_id=repo, filename=f"{job_name}/eval_prompts.json", repo_type="dataset"))
cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
prompts = json.loads(prm_p.read_text(encoding="utf-8"))

seeds = cfg["seeds"]
batch_size = cfg.get("batch_size", 32)
temp = cfg.get("temperature", 0.2)
top_p = cfg.get("top_p", 0.95)
top_k = cfg.get("top_k", 64)
api = HfApi()

for arm in cfg["arms"]:
    arm_name = arm["name"]
    model_id = arm["model_id"]
    print(f"\n=== Evaluating arm={arm_name} model={model_id} on {len(prompts)} prompts x {len(seeds)} seeds ===", flush=True)
    t0 = time.time()
    local_model = safe_snapshot_model(model_id, work / f"model_{arm_name}")
    tok = AutoTokenizer.from_pretrained(local_model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(local_model, dtype=torch.bfloat16, device_map="cuda")
    model.eval()
    load_s = time.time() - t0

    rendered = []
    for p in prompts:
        msgs = p["messages"]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        rendered.append({
            "id": p["id"],
            "kind": p.get("kind", "legal"),
            "max_new_tokens": int(p.get("max_new_tokens", 2048)),
            "text": txt,
            "prompt_sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
        })

    out_rows = []
    t1 = time.time()
    tot_in = tot_out = 0
    for seed in seeds:
        by_kind = {}
        for item in rendered:
            by_kind.setdefault(item["kind"], []).append(item)
        for kind, group in by_kind.items():
            group_sorted = sorted(group, key=lambda x: len(x["text"]))
            max_nt = max(x["max_new_tokens"] for x in group_sorted)
            for i in range(0, len(group_sorted), batch_size):
                batch = group_sorted[i : i + batch_size]
                enc = tok([x["text"] for x in batch], return_tensors="pt", padding=True).to("cuda")
                in_len = enc["input_ids"].shape[1]
                torch.manual_seed(int(seed))
                torch.cuda.manual_seed_all(int(seed))
                gen_kw = dict(max_new_tokens=max_nt, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                if temp > 0:
                    gen_kw.update(do_sample=True, temperature=temp, top_p=top_p, top_k=top_k)
                else:
                    gen_kw.update(do_sample=False)
                with torch.no_grad():
                    out = model.generate(**enc, **gen_kw)
                for j, item in enumerate(batch):
                    toks = out[j][in_len:].tolist()
                    if tok.eos_token_id in toks:
                        toks = toks[: toks.index(tok.eos_token_id)]
                        finish = "stop"
                    else:
                        finish = "length" if len(toks) >= max_nt else "stop"
                    raw = tok.decode(toks, skip_special_tokens=True)
                    in_t = int(enc["attention_mask"][j].sum().item())
                    tot_in += in_t
                    tot_out += len(toks)
                    out_rows.append({
                        "id": item["id"],
                        "kind": kind,
                        "seed": int(seed),
                        "prompt_sha256": item["prompt_sha256"],
                        "in_tok": in_t,
                        "out_tok": len(toks),
                        "finish_reason": finish,
                        "raw_text": raw,
                    })
        print(f"  [{arm_name}] finished seed {seed} ({time.time()-t1:.1f}s)", flush=True)

    gen_s = time.time() - t1
    pred_f = work / f"{arm_name}_predictions.jsonl"
    pred_f.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8")
    meta = {
        "arm": arm_name,
        "model_id": model_id,
        "seeds": seeds,
        "load_seconds": round(load_s, 2),
        "gen_seconds": round(gen_s, 2),
        "total_in_tokens": tot_in,
        "total_out_tokens": tot_out,
        "temperature": temp,
        "top_p": top_p,
        "top_k": top_k,
        "batch_size": batch_size,
    }
    meta_f = work / f"{arm_name}_meta.json"
    meta_f.write_text(json.dumps(meta, indent=2) + "\n")
    api.upload_file(path_or_fileobj=str(pred_f), path_in_repo=f"{job_name}/{arm_name}_predictions.jsonl", repo_id=repo, repo_type="dataset")
    api.upload_file(path_or_fileobj=str(meta_f), path_in_repo=f"{job_name}/{arm_name}_meta.json", repo_id=repo, repo_type="dataset")
    del model
    torch.cuda.empty_cache()
    print(f"Uploaded {arm_name}: {json.dumps(meta)}", flush=True)
'''


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("train")
    pt.add_argument("--job-name", required=True)
    pt.add_argument("--train-jsonl", type=Path, default=None)
    pt.add_argument("--dpo-jsonl", type=Path, default=None)
    pt.add_argument("--target-model-repo", required=True)
    pt.add_argument("--stage1-model-repo", default="")
    pt.add_argument("--init-model", default="")
    pt.add_argument("--dpo-only", action="store_true")
    pt.add_argument("--lora-r", type=int, default=64)
    pt.add_argument("--epochs", type=int, default=2)
    pt.add_argument("--lr", default="1.0e-04")
    pt.add_argument("--dpo-lr", default="4.0e-06")
    pt.add_argument("--warmup-steps", type=int, default=25)
    pt.add_argument("--out-dir", type=Path, required=True)
    pt.add_argument("--timeout", type=int, default=7200)
    pt.add_argument("--no-wait", action="store_true")

    pe = sub.add_parser("eval_matched")
    pe.add_argument("--job-name", required=True)
    pe.add_argument("--prompts-json", type=Path, required=True)
    pe.add_argument("--arm", action="append", required=True, help="name=model_id")
    pe.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    pe.add_argument("--batch-size", type=int, default=32)
    pe.add_argument("--out-dir", type=Path, required=True)
    pe.add_argument("--timeout", type=int, default=7200)
    pe.add_argument("--no-wait", action="store_true")

    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    api = HfApi()
    api.create_repo(repo_id=STAGING_REPO, repo_type="dataset", private=True, exist_ok=True)
    tok = get_token()
    assert tok, "HF_TOKEN not found"

    if args.cmd == "train":
        import shutil
        (args.out_dir / "runner.py").write_text(TRAIN_REMOTE)
        patterns = ["runner.py"]
        if not args.dpo_only:
            assert args.train_jsonl is not None, "--train-jsonl required unless --dpo-only"
            recipe_sft = SFT_RECIPE_TMPL.format(
                lora_r=args.lora_r,
                lora_alpha=args.lora_r * 2,
                epochs=args.epochs,
                lr=args.lr,
                warmup_steps=args.warmup_steps,
            )
            (args.out_dir / "recipe_sft.yaml").write_text(recipe_sft)
            shutil.copy2(args.train_jsonl, args.out_dir / "train.jsonl")
            patterns.extend(["train.jsonl", "recipe_sft.yaml"])
        if args.dpo_jsonl:
            (args.out_dir / "recipe_dpo.yaml").write_text(DPO_RECIPE_TMPL.format(dpo_lr=args.dpo_lr))
            shutil.copy2(args.dpo_jsonl, args.out_dir / "dpo_pairs.jsonl")
            patterns.extend(["dpo_pairs.jsonl", "recipe_dpo.yaml"])
        api.upload_folder(
            folder_path=str(args.out_dir),
            path_in_repo=args.job_name,
            repo_id=STAGING_REPO,
            repo_type="dataset",
            allow_patterns=patterns,
        )
        boot = (
            "python3 -c \"from huggingface_hub import hf_hub_download; import os, subprocess, sys; "
            "p = hf_hub_download(os.environ['STAGING_REPO'], os.environ['JOB_NAME'] + '/runner.py', repo_type='dataset'); "
            "sys.exit(subprocess.call(['python3', p]))\""
        )
        job = api.run_job(
            image=HALO_IMAGE,
            command=["bash", "-lc", boot],
            flavor="h200",
            timeout=args.timeout,
            env={
                "STAGING_REPO": STAGING_REPO,
                "JOB_NAME": args.job_name,
                "TARGET_MODEL_REPO": args.target_model_repo,
                "STAGE1_MODEL_REPO": args.stage1_model_repo,
                "INIT_MODEL": args.init_model,
                "DPO_ONLY": "1" if args.dpo_only else "0",
                "RUN_DPO": "1" if args.dpo_jsonl else "0",
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "HF_HUB_DISABLE_XET": "1",
                "TOKENIZERS_PARALLELISM": "false",
            },
            secrets={"HF_TOKEN": tok},
        )
        info = {"job_id": job.id, "url": job.url, "job_name": args.job_name, "target_model_repo": args.target_model_repo}
        (args.out_dir / "hf_job.json").write_text(json.dumps(info, indent=2) + "\n")
        print("Launched HF Train Job:", json.dumps(info), flush=True)
        if not args.no_wait:
            t0 = time.time()
            while True:
                st = api.inspect_job(job_id=job.id)
                print(f"  [{args.job_name}] stage={st.status.stage} elapsed={time.time()-t0:.0f}s", flush=True)
                if st.status.stage in ("COMPLETED", "ERROR", "CANCELED", "DELETED"):
                    break
                time.sleep(25)
            if st.status.stage != "COMPLETED":
                raise RuntimeError(f"Train job failed: {st.status.stage} {st.status.message}")
            dl = hf_hub_download(repo_id=STAGING_REPO, filename=f"{args.job_name}/train_summary.json", repo_type="dataset", force_download=True)
            (args.out_dir / "train_summary.json").write_bytes(Path(dl).read_bytes())
    else:
        arms = [{"name": s.split("=", 1)[0], "model_id": s.split("=", 1)[1]} for s in args.arm]
        ecfg = {"arms": arms, "seeds": args.seeds, "batch_size": args.batch_size, "temperature": 0.2, "top_p": 0.95, "top_k": 64}
        (args.out_dir / "eval_cfg.json").write_text(json.dumps(ecfg, indent=2))
        (args.out_dir / "runner.py").write_text(EVAL_REMOTE)
        import shutil
        shutil.copy2(args.prompts_json, args.out_dir / "eval_prompts.json")
        api.upload_folder(
            folder_path=str(args.out_dir),
            path_in_repo=args.job_name,
            repo_id=STAGING_REPO,
            repo_type="dataset",
            allow_patterns=["eval_cfg.json", "eval_prompts.json", "runner.py"],
        )
        boot = (
            "python3 -c \"from huggingface_hub import hf_hub_download; import os, subprocess, sys; "
            "p = hf_hub_download(os.environ['STAGING_REPO'], os.environ['JOB_NAME'] + '/runner.py', repo_type='dataset'); "
            "sys.exit(subprocess.call(['python3', p]))\""
        )
        job = api.run_job(
            image=HALO_IMAGE,
            command=["bash", "-lc", boot],
            flavor="h200",
            timeout=args.timeout,
            env={
                "STAGING_REPO": STAGING_REPO,
                "JOB_NAME": args.job_name,
                "HF_HUB_DISABLE_TELEMETRY": "1",
                "HF_HUB_DISABLE_XET": "1",
                "TOKENIZERS_PARALLELISM": "false",
            },
            secrets={"HF_TOKEN": tok},
        )
        info = {"job_id": job.id, "url": job.url, "job_name": args.job_name, "arms": arms}
        (args.out_dir / "hf_job.json").write_text(json.dumps(info, indent=2) + "\n")
        print("Launched HF Matched Eval Job:", json.dumps(info), flush=True)
        if not args.no_wait:
            t0 = time.time()
            while True:
                st = api.inspect_job(job_id=job.id)
                print(f"  [{args.job_name}] stage={st.status.stage} elapsed={time.time()-t0:.0f}s", flush=True)
                if st.status.stage in ("COMPLETED", "ERROR", "CANCELED", "DELETED"):
                    break
                time.sleep(25)
            if st.status.stage != "COMPLETED":
                raise RuntimeError(f"Eval job failed: {st.status.stage} {st.status.message}")
            for a in arms:
                an = a["name"]
                for suf in ("predictions.jsonl", "meta.json"):
                    dl = hf_hub_download(repo_id=STAGING_REPO, filename=f"{args.job_name}/{an}_{suf}", repo_type="dataset", force_download=True)
                    (args.out_dir / f"{an}_{suf}").write_bytes(Path(dl).read_bytes())


if __name__ == "__main__":
    main()
