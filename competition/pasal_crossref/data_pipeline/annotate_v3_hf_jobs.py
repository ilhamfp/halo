"""Run fast offline vLLM batch inference on Hugging Face Jobs (1x H200) using Halo's vLLM image.

Supports:
- 3-family non-Qwen annotation (`Mistral-Small-3.2-24B`, `Gemma-4-26B-A4B`, `gpt-oss-20b`)
- Strong larger zero-shot baselines (`Qwen3-32B`, etc.)
- Guided-JSON schema-constrained `Qwen3-4B` control (`--guided-json`, replacing OOD fmt_ctrl)
- Fast vLLM serving throughput & cost benchmarking

Stages inputs/outputs exclusively through a PRIVATE HF dataset repo (`private=True`).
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

from schema import SYSTEM_PROMPT, format_user_prompt

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1"
STAGING_REPO = "ilhamfp/PasalCrossRef-V3-Staging"

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "references": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "relation": {"type": "string", "enum": ["merujuk", "dasar_hukum", "mengubah", "mencabut", "menyatakan_tidak_berlaku"]},
                    "scope": {"type": ["string", "null"], "enum": ["total", "partial", "unknown", None]},
                    "target_kind": {"type": "string", "enum": ["self", "external"]},
                    "instrument_type": {"type": ["string", "null"]},
                    "number": {"type": ["string", "null"]},
                    "year": {"type": ["integer", "null"]},
                    "issuer_region": {"type": ["string", "null"]},
                    "pasal": {"type": ["string", "null"]},
                    "ayat": {"type": ["string", "null"]},
                    "huruf": {"type": ["string", "null"]},
                    "angka": {"type": ["string", "null"]},
                    "evidence": {"type": "string"},
                },
                "required": [
                    "relation", "scope", "target_kind", "instrument_type", "number",
                    "year", "issuer_region", "pasal", "ayat", "huruf", "angka", "evidence",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["references"],
    "additionalProperties": False,
}

REMOTE_RUNNER = r'''
import json, os, requests, sys, time
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from vllm import LLM, SamplingParams

repo = os.environ["STAGING_REPO"]
job_name = os.environ["JOB_NAME"]
work = Path("/tmp/vllm_job")
work.mkdir(parents=True, exist_ok=True)

cfg_p = Path(hf_hub_download(repo_id=repo, filename=f"{job_name}/job_cfg.json", repo_type="dataset"))
prm_p = Path(hf_hub_download(repo_id=repo, filename=f"{job_name}/prompts.json", repo_type="dataset"))
cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
prompts = json.loads(prm_p.read_text(encoding="utf-8"))
model_id = cfg["model_id"]

t0 = time.time()
local_model = model_id
try:
    local_model = snapshot_download(repo_id=model_id, ignore_patterns=["sft_adapter/*", "dpo_adapter/*"])
except Exception as e:
    print(f"snapshot_download fallback for {model_id}: {e}", flush=True)
    dst_dir = work / "model_dl"
    dst_dir.mkdir(parents=True, exist_ok=True)
    api_l = HfApi()
    tok_h = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get("HF_TOKEN") else {}
    for fn in api_l.list_repo_files(repo_id=model_id, repo_type="model"):
        if fn.startswith(("sft_adapter/", "dpo_adapter/")) or fn == ".gitattributes":
            continue
        out_p = dst_dir / fn
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(f"https://huggingface.co/{model_id}/resolve/main/{fn}", headers=tok_h, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(out_p, "wb") as f:
                for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)
    local_model = str(dst_dir)

llm_kw = dict(
    model=local_model,
    dtype="bfloat16",
    max_model_len=cfg.get("max_model_len", 6144),
    gpu_memory_utilization=cfg.get("gpu_mem", 0.90),
    tensor_parallel_size=1,
    trust_remote_code=False,
)
if cfg.get("text_only_vlm"):
    llm_kw["limit_mm_per_prompt"] = {"image": 0}
for k in ("revision", "tokenizer_mode", "config_format", "load_format"):
    if cfg.get(k):
        llm_kw[k] = cfg[k]

llm = LLM(**llm_kw)
load_s = time.time() - t0
print(f"Loaded {model_id} in {load_s:.1f}s for {len(prompts)} prompts", flush=True)

conversations = []
for p in prompts:
    if "messages" in p:
        conversations.append(p["messages"])
    else:
        conversations.append([
            {"role": "system", "content": p["system"]},
            {"role": "user", "content": p["user"]},
        ])

sp_extra = {}
if cfg.get("guided_json_schema"):
    schema_obj = cfg["guided_json_schema"]
    try:
        from vllm.sampling_params import StructuredOutputsParams
        sp_extra["structured_outputs"] = StructuredOutputsParams(json=schema_obj)
        print("Enabled vLLM StructuredOutputsParams(json=...)", flush=True)
    except Exception:
        from vllm.sampling_params import GuidedDecodingParams
        sp_extra["guided_decoding"] = GuidedDecodingParams(json=schema_obj)
        print("Enabled vLLM GuidedDecodingParams(json=...)", flush=True)

seeds = cfg.get("seeds") or [cfg.get("seed", 42)]
rows = []
tot_in = 0
tot_out = 0
t1 = time.time()
chat_kw = {}
if cfg.get("disable_thinking"):
    chat_kw["chat_template_kwargs"] = {"enable_thinking": False}

for seed in seeds:
    sp = SamplingParams(
        temperature=cfg.get("temperature", 0.0),
        top_p=cfg.get("top_p", 1.0 if cfg.get("temperature", 0.0) == 0.0 else 0.95),
        top_k=cfg.get("top_k", -1 if cfg.get("temperature", 0.0) == 0.0 else 64),
        max_tokens=cfg.get("max_tokens", 2048),
        seed=int(seed),
        **sp_extra,
    )
    outputs = llm.chat(conversations, sampling_params=sp, use_tqdm=False, **chat_kw)
    for p, o in zip(prompts, outputs):
        in_t = len(o.prompt_token_ids or [])
        out_t = len(o.outputs[0].token_ids or [])
        tot_in += in_t
        tot_out += out_t
        rows.append({
            "id": p["id"],
            "seed": int(seed),
            "work_id": p.get("work_id"),
            "node_id": p.get("node_id"),
            "in_tok": in_t,
            "out_tok": out_t,
            "finish_reason": o.outputs[0].finish_reason,
            "raw": o.outputs[0].text,
        })
    print(f"Finished seed {seed}: total_rows={len(rows)} elapsed={time.time()-t1:.1f}s", flush=True)

gen_s = time.time() - t1
pred_path = work / "predictions.jsonl"
pred_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
meta = {
    "job_name": job_name,
    "model_id": model_id,
    "guided_json": bool(cfg.get("guided_json_schema")),
    "seeds": seeds,
    "n_prompts": len(prompts),
    "n_outputs": len(rows),
    "load_seconds": round(load_s, 2),
    "gen_seconds": round(gen_s, 2),
    "items_per_sec": round(len(rows) / max(gen_s, 1e-6), 2),
    "total_in_tokens": tot_in,
    "total_out_tokens": tot_out,
}
meta_path = work / "meta.json"
meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

api = HfApi()
api.upload_file(path_or_fileobj=str(pred_path), path_in_repo=f"{job_name}/predictions.jsonl", repo_id=repo, repo_type="dataset")
api.upload_file(path_or_fileobj=str(meta_path), path_in_repo=f"{job_name}/meta.json", repo_id=repo, repo_type="dataset")
print("UPLOADED DONE:", json.dumps(meta), flush=True)
'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Comma-separated JSONL input files")
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=6144)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--text-only-vlm", action="store_true")
    parser.add_argument("--guided-json", action="store_true")
    parser.add_argument("--tokenizer-mode", default=None)
    parser.add_argument("--config-format", default=None)
    parser.add_argument("--load-format", default=None)
    parser.add_argument("--no-wait", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_DISABLE_XET"] = "1"

    prompts: list[dict[str, Any]] = []
    for pstr in args.input.split(","):
        p = Path(pstr.strip())
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            prompts.append({
                "id": item["id"],
                "work_id": item["work"]["id"],
                "node_id": item.get("node_id"),
                "system": SYSTEM_PROMPT,
                "user": format_user_prompt(item),
            })

    cfg: dict[str, Any] = {
        "model_id": args.model_id,
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "temperature": args.temperature,
        "seeds": args.seeds,
        "disable_thinking": args.disable_thinking,
        "text_only_vlm": args.text_only_vlm,
        "tokenizer_mode": args.tokenizer_mode,
        "config_format": args.config_format,
        "load_format": args.load_format,
        "guided_json_schema": JSON_SCHEMA if args.guided_json else None,
    }
    cfg_p = args.out_dir / "job_cfg.json"
    prm_p = args.out_dir / "prompts.json"
    run_p = args.out_dir / "runner.py"
    cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    prm_p.write_text(json.dumps(prompts, ensure_ascii=False), encoding="utf-8")
    run_p.write_text(REMOTE_RUNNER, encoding="utf-8")

    api = HfApi()
    api.create_repo(repo_id=STAGING_REPO, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(args.out_dir),
        path_in_repo=args.job_name,
        repo_id=STAGING_REPO,
        repo_type="dataset",
        allow_patterns=["job_cfg.json", "prompts.json", "runner.py"],
    )

    tok = get_token()
    assert tok, "HF_TOKEN not found"
    boot = (
        "python3 -c \"from huggingface_hub import hf_hub_download; "
        "import os, subprocess, sys; "
        "p = hf_hub_download(os.environ['STAGING_REPO'], os.environ['JOB_NAME'] + '/runner.py', repo_type='dataset'); "
        "sys.exit(subprocess.call(['python3', p]))\""
    )
    job = api.run_job(
        image=VLLM_IMAGE,
        command=["bash", "-lc", boot],
        flavor=args.flavor,
        timeout=args.timeout,
        env={
            "STAGING_REPO": STAGING_REPO,
            "JOB_NAME": args.job_name,
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_XET": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_USAGE_STATS_SERVER": "0",
        },
        secrets={"HF_TOKEN": tok},
    )
    info = {"job_id": job.id, "url": job.url, "job_name": args.job_name, "model_id": args.model_id, "flavor": args.flavor, "n_prompts": len(prompts)}
    (args.out_dir / "hf_job.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Launched HF Job:", json.dumps(info), flush=True)

    if args.no_wait:
        return

    t0 = time.time()
    while True:
        st = api.inspect_job(job_id=job.id)
        stage = st.status.stage
        print(f"  [{args.job_name}] stage={stage} elapsed={time.time()-t0:.0f}s", flush=True)
        if stage in ("COMPLETED", "ERROR", "CANCELED", "DELETED"):
            break
        time.sleep(20)
    if stage != "COMPLETED":
        raise RuntimeError(f"HF Job {job.id} ended with stage={stage}: {st.status.message}")

    for fn in ("predictions.jsonl", "meta.json"):
        dl = hf_hub_download(repo_id=STAGING_REPO, filename=f"{args.job_name}/{fn}", repo_type="dataset", force_download=True)
        (args.out_dir / fn).write_bytes(Path(dl).read_bytes())
    print(f"Downloaded results for {args.job_name} -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
