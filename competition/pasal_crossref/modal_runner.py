"""Reproducible Modal 1x H200 runner for Pasal-CrossRef-Gemma-4-E4B (ft-gemma + modal partner track).

Executes all GPU stages inside White Circle Halo 1.3.1 official ECR images on Modal 1x H200
using Modal Volume v2 (zero custom Docker builds; set MODAL_IMAGE_BUILDER_VERSION=2025.06):
  - `train`: Single unbroken Halo 1.3.1 Stage-1 SFT (r=64) -> NVMe merge -> Stage-2 Balanced DPO (r=32)
             -> exact stacked r=96 PEFT LoRA adapter + GPU parity verification.
  - `eval`:  Single-job matched 3-seed evaluation across unseen 2026 splits + 100 general controls.
  - `vllm`:  Modal 1x H200 vLLM serving throughput & parity benchmark (`halo:vllm-0.32.0-1.3.1`),
             supporting both dynamic LoRA (`--enable-lora --max-lora-rank 128`) and 10s NVMe
             pure-safetensors shard-folded merged serving.

Usage:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 python3 competition/pasal_crossref/modal_runner.py train --run-name full_e4b_v1 --out-dir ./modal_out/train
  MODAL_IMAGE_BUILDER_VERSION=2025.06 python3 competition/pasal_crossref/modal_runner.py eval --job-name matched_2026 --out-dir ./modal_out/eval --arm base_zs=google/gemma-4-E4B-it --arm tuned=ilhamfp/Pasal-CrossRef-Gemma-4-E4B --splits test reserve firecrawl_live
  MODAL_IMAGE_BUILDER_VERSION=2025.06 python3 competition/pasal_crossref/modal_runner.py vllm --job-name vllm_merged --out-dir ./modal_out/vllm --adapter-path ilhamfp/Pasal-CrossRef-Gemma-4-E4B --serve-mode merged --concurrency 64
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
import modal  # noqa: E402

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1"
VOLUME_NAME = "pasal-gemma-crossref-vol"
BASE_MODEL = "google/gemma-4-E4B-it"
SCRIPT_DIR = Path(__file__).resolve().parent

H200_RATE_PER_SEC = 0.001386
CPU_RATE_PER_CORE_SEC = 0.0000131
MEM_RATE_PER_GIB_SEC = 0.00000222


def estimate_cost(wall_s: float, cpus: int, mem_gib: int) -> float:
    return round(
        wall_s * (H200_RATE_PER_SEC + cpus * CPU_RATE_PER_CORE_SEC + mem_gib * MEM_RATE_PER_GIB_SEC),
        4,
    )


def _upload_code(vol: modal.Volume) -> None:
    with vol.batch_upload(force=True) as batch:
        for fn in (
            "schema.py",
            "scorer.py",
            "baselines.py",
            "eval_harness.py",
            "eval_repro.py",
            "stack_lora_adapters.py",
            "recipe_sft.yaml",
            "recipe_dpo.yaml",
            "train.sh",
            "evaluate.sh",
        ):
            p = SCRIPT_DIR / fn
            if p.exists():
                batch.put_file(str(p), f"/code/{fn}")
        for fn in ("grade_general.py", "score_controls.py"):
            p = SCRIPT_DIR / "controls" / fn
            if p.exists():
                batch.put_file(str(p), f"/code/controls/{fn}")


def _run_sandbox(
    app_name: str,
    image_ref: str,
    cmd: list[str],
    vol: modal.Volume,
    timeout: int,
    out_dir: Path,
    log_prefix: str,
    cpus: int = 8,
    mem_gib: int = 128,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    app = modal.App.lookup(app_name, create_if_missing=True)
    image = modal.Image.from_registry(image_ref).entrypoint([])
    secrets = []
    if os.environ.get("HF_TOKEN"):
        secrets.append(modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]}))
    t0 = time.time()
    sb = modal.Sandbox.create(
        *cmd,
        app=app,
        image=image,
        gpu="H200",
        cpu=(cpus, cpus),
        memory=(mem_gib * 1024, mem_gib * 1024),
        timeout=timeout,
        volumes={"/mnt/work": vol},
        secrets=secrets,
        env={
            "HF_HOME": "/mnt/work/hf",
            "HF_DATASETS_CACHE": "/mnt/work/hf/datasets",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_XET": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "WANDB_DISABLED": "true",
        },
    )
    print(f"[modal] Sandbox {sb.object_id} launched ({app_name}, H200, {image_ref})", flush=True)
    status = "error"
    rc = -1
    try:
        sb.wait()
        rc = sb.returncode
        (out_dir / f"{log_prefix}.stdout.log").write_text(sb.stdout.read(), encoding="utf-8")
        (out_dir / f"{log_prefix}.stderr.log").write_text(sb.stderr.read(), encoding="utf-8")
        if rc != 0:
            raise RuntimeError(f"Modal Sandbox {sb.object_id} exited {rc}")
        status = "completed"
    finally:
        wall = time.time() - t0
        receipt = {
            "sandbox_id": sb.object_id,
            "app_name": app_name,
            "provider": "Modal",
            "gpu": "H200",
            "image": image_ref,
            "status": status,
            "returncode": rc,
            "wall_seconds": round(wall, 2),
            "gpu_only_usd": round(wall * H200_RATE_PER_SEC, 4),
            "est_usd": estimate_cost(wall, cpus, mem_gib),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        (out_dir / f"{log_prefix}_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print("[modal] Receipt:", json.dumps(receipt), flush=True)
    return receipt


VLLM_BENCH_PY = r'''
import json, os, shutil, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

job_dir = Path(sys.argv[1])
cfg = json.loads((job_dir / "vllm_cfg.json").read_text(encoding="utf-8"))
sys.path.insert(0, "/mnt/work/code")
from eval_harness import build_prompt_rows, load_jsonl, score_prediction_list

base_model = cfg["base_model"]
adapter_ref = cfg["adapter_path"]
serve_mode = cfg["serve_mode"]
concurrency = int(cfg["concurrency"])
max_lora_rank = int(cfg["max_lora_rank"])

adapter_dir = Path(adapter_ref) if Path(adapter_ref).exists() else Path(snapshot_download(repo_id=adapter_ref))
split_files = {"test": "test_gold.jsonl", "reserve": "reserve_gold.jsonl", "firecrawl_live": "firecrawl_live_2026_gold.jsonl"}
gold_by_split = {
    sp: load_jsonl(Path(hf_hub_download(repo_id="ilhamfp/PasalCrossRef-Bench-2026", filename=split_files[sp], repo_type="dataset")))
    for sp in cfg["splits"]
}
prompts = []
for sp in cfg["splits"]:
    prompts.extend(build_prompt_rows(gold_by_split[sp], max_new_tokens=2048))

port = 8000
served_name = "pasal-gemma-4-e4b"
if serve_mode == "lora":
    cmd = [
        "vllm", "serve", base_model, "--port", str(port), "--dtype", "bfloat16",
        "--max-model-len", "8192", "--gpu-memory-utilization", "0.90",
        "--enable-lora", "--max-lora-rank", str(max_lora_rank),
        "--lora-modules", f"{served_name}={adapter_dir}",
    ]
else:
    import torch
    from safetensors.torch import load_file, save_file
    merged_dir = Path("/tmp/vllm_merged_gemma4")
    shutil.rmtree(merged_dir, ignore_errors=True)
    merged_dir.mkdir(parents=True)
    base_snap = Path(snapshot_download(repo_id=base_model))
    acfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scale = float(acfg["lora_alpha"]) / float(acfg["r"])
    aw = load_file(str(adapter_dir / "adapter_model.safetensors"))
    lora_by_w = {
        k[: -len(".lora_A.weight")].replace("base_model.model.", "", 1) + ".weight": (aw[k], aw[k.replace(".lora_A.weight", ".lora_B.weight")])
        for k in aw if k.endswith(".lora_A.weight")
    }
    for f in sorted(base_snap.iterdir()):
        if not f.is_file():
            continue
        if f.suffix == ".safetensors":
            tensors = load_file(str(f))
            for wk, t in list(tensors.items()):
                if wk in lora_by_w:
                    a, b = lora_by_w[wk]
                    tensors[wk] = (t.float() + scale * (b.float() @ a.float())).to(t.dtype).contiguous()
            save_file(tensors, str(merged_dir / f.name))
        else:
            shutil.copy2(f, merged_dir / f.name)
    cmd = [
        "vllm", "serve", str(merged_dir), "--served-model-name", served_name,
        "--port", str(port), "--dtype", "bfloat16", "--max-model-len", "8192", "--gpu-memory-utilization", "0.90",
    ]

log_f = (job_dir / "vllm_server.log").open("w", encoding="utf-8")
t_load = time.time()
proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env={**os.environ, "VLLM_SERVER_DEV_MODE": "0"})
for _ in range(360):
    if proc.poll() is not None:
        raise RuntimeError(f"vLLM exited early rc={proc.returncode}")
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            if r.status == 200:
                break
    except Exception:
        pass
    time.sleep(1.0)
load_s = time.time() - t_load

def call_one(p):
    body = json.dumps({"model": served_name, "messages": p["messages"], "temperature": 0.0, "max_tokens": 2048, "seed": 42}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode())
    u = d.get("usage") or {}
    return {"id": p["id"], "kind": "legal", "seed": 42, "in_tok": int(u.get("prompt_tokens", 0)), "out_tok": int(u.get("completion_tokens", 0)), "raw_text": (d["choices"][0].get("message") or {}).get("content") or ""}

_ = call_one(prompts[0])
t_gen = time.time()
with ThreadPoolExecutor(max_workers=concurrency) as ex:
    preds = list(ex.map(call_one, prompts))
gen_s = time.time() - t_gen
proc.terminate()
log_f.close()

ips = len(preds) / max(gen_s, 1e-6)
meta = {
    "serve_mode": serve_mode, "concurrency": concurrency, "n_outputs": len(preds),
    "load_seconds": round(load_s, 2), "gen_seconds": round(gen_s, 2),
    "items_per_sec": round(ips, 2), "gpu_only_usd_per_1k": round((1000.0 / ips) * 0.001386, 4),
    "split_scores": {sp: score_prediction_list(gold_by_split[sp], preds)[0]["overall_pooled"] for sp in cfg["splits"]},
}
(job_dir / "vllm_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
print(json.dumps(meta, indent=2), flush=True)
'''


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("train")
    pt.add_argument("--run-name", default="full_e4b_v1")
    pt.add_argument("--out-dir", type=Path, required=True)
    pt.add_argument("--timeout", type=int, default=7200)

    pe = sub.add_parser("eval")
    pe.add_argument("--job-name", default="matched_2026")
    pe.add_argument("--out-dir", type=Path, required=True)
    pe.add_argument("--arm", action="append", required=True, help="name=model_id")
    pe.add_argument("--splits", nargs="+", default=["test", "reserve", "firecrawl_live"])
    pe.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    pe.add_argument("--timeout", type=int, default=10800)

    pv = sub.add_parser("vllm")
    pv.add_argument("--job-name", default="vllm_merged")
    pv.add_argument("--out-dir", type=Path, required=True)
    pv.add_argument("--adapter-path", default="ilhamfp/Pasal-CrossRef-Gemma-4-E4B")
    pv.add_argument("--serve-mode", choices=["lora", "merged"], default="merged")
    pv.add_argument("--max-lora-rank", type=int, default=128)
    pv.add_argument("--concurrency", type=int, default=64)
    pv.add_argument("--splits", nargs="+", default=["test", "reserve", "firecrawl_live"])
    pv.add_argument("--timeout", type=int, default=3600)

    args = p.parse_args()
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
    _upload_code(vol)

    if args.cmd == "train":
        out_run = shlex.quote(f"/mnt/work/runs/{args.run_name}")
        cmd = ["bash", "-lc", f"REPO_ROOT=/workspace OUT_DIR={out_run} bash /mnt/work/code/train.sh"]
        _run_sandbox("pasal-gemma-crossref-train", HALO_IMAGE, cmd, vol, args.timeout, args.out_dir, f"train_{args.run_name}")
    elif args.cmd == "eval":
        parts = []
        for spec in args.arm:
            name, mid = spec.split("=", 1)
            splits_s = " ".join(shlex.quote(s) for s in args.splits)
            seeds_s = " ".join(str(s) for s in args.seeds)
            out_eval = shlex.quote(f"/mnt/work/evals/{args.job_name}/{name}")
            parts.append(
                f"python3 /mnt/work/code/eval_repro.py --model {shlex.quote(mid)} --splits {splits_s} --seeds {seeds_s} "
                f"--batch-size 32 --max-new-tokens 2048 --temperature 0.2 --top-p 0.95 --top-k 64 "
                f"--out-dir {out_eval}"
            )
        _run_sandbox("pasal-gemma-crossref-eval", HALO_IMAGE, ["bash", "-lc", " && ".join(parts)], vol, args.timeout, args.out_dir, f"eval_{args.job_name}")
    else:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        cfg_f = args.out_dir / "vllm_cfg.json"
        w_f = args.out_dir / "run_vllm.py"
        cfg_f.write_text(json.dumps({
            "base_model": BASE_MODEL, "adapter_path": args.adapter_path, "serve_mode": args.serve_mode,
            "max_lora_rank": args.max_lora_rank, "concurrency": args.concurrency, "splits": args.splits,
        }, indent=2) + "\n")
        w_f.write_text(VLLM_BENCH_PY.lstrip())
        remote_dir = f"/vllm/{args.job_name}"
        with vol.batch_upload(force=True) as batch:
            batch.put_file(str(cfg_f), f"{remote_dir}/vllm_cfg.json")
            batch.put_file(str(w_f), f"{remote_dir}/run_vllm.py")
        _run_sandbox("pasal-gemma-crossref-vllm", VLLM_IMAGE, ["python3", f"/mnt/work{remote_dir}/run_vllm.py", f"/mnt/work{remote_dir}"], vol, args.timeout, args.out_dir, f"vllm_{args.job_name}")
        subprocess.run(["modal", "volume", "get", "--force", VOLUME_NAME, f"{remote_dir}/vllm_meta.json", str(args.out_dir / "vllm_meta.json")], check=False)


if __name__ == "__main__":
    main()
