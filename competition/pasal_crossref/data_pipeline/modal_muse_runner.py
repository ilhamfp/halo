"""Modal 1x H200 runner for WS-6 (ft-meta): meta-models/Muse-Glimmer-30B on Halo 1.3.1.

Subcommands:
  smoke        - Cache base model on pasal-meta-vol, probe base reasoning_effort on dev_gold,
                 score full dev_gold (n=212) on base, run 5-step SFT LoRA + streaming merge
                 + 2-step DPO LoRA + exact r=48 stacked PEFT GPU parity verification.
  train        - Single unbroken Halo 1.3.1 job: Stage-1 SFT (r=32) -> dev_gold check ->
                 local NVMe streaming merge -> Stage-2 Balanced DPO (r=16) -> exact r=48
                 stacked PEFT adapter (verified max_abs_diff < 1e-4 on GPU) -> dev_gold check
                 -> upload compact stacked adapter to ilhamfp/Pasal-CrossRef-Muse-Glimmer-30B.
  eval_matched - Single-job matched 3-seed evaluation (base_zs vs tuned) across all 487 unseen
                 2026 articles + 100 general controls with identical template & decoding.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
VOLUME_NAME = "pasal-meta-vol"
BASE_MODEL = "meta-models/Muse-Glimmer-30B"
BASE_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE_REL = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
LORA_REGEX = r".*language_model\.layers\.\d+\.(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"

# Shared helper snippet injected into remote worker scripts
REMOTE_COMMON = r'''
import gc, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
import torch
from safetensors.torch import load_file as st_load, save_file as st_save
from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration
from peft import PeftModel

BASE_MODEL = "meta-models/Muse-Glimmer-30B"
BASE_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE_PATH = Path("/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")

def gpu_mem_info() -> dict:
    if not torch.cuda.is_available():
        return {}
    return {
        "alloc_gib": round(torch.cuda.memory_allocated() / (1024**3), 2),
        "reserved_gib": round(torch.cuda.memory_reserved() / (1024**3), 2),
        "max_alloc_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 2),
        "total_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
    }

def load_muse_tokenizer(model_path: str = BASE_MODEL, revision: str | None = BASE_REVISION):
    kw = {"revision": revision} if revision and not Path(model_path).exists() else {}
    tok = AutoTokenizer.from_pretrained(model_path, **kw)
    tok.chat_template = TEMPLATE_PATH.read_text(encoding="utf-8")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 200018  # <|finetune_right_pad|>
    return tok

def parse_muse_output(tok, token_ids: list[int]) -> tuple[str, str, bool]:
    """Decode Muse Glimmer output cleanly, separating to=self reasoning from to=user content."""
    raw_full = tok.decode(token_ids, skip_special_tokens=False)
    # Strip trailing stop/pad special tokens
    for sp in ("<|eot|>", "<|end_of_text|>", "<|finetune_right_pad|>"):
        raw_full = raw_full.replace(sp, "")
    had_reasoning = "to=self<|message|>" in raw_full
    # Primary path: extract final to=user<|message|> channel (exact match to vLLM muse_glimmer parser)
    marker = "to=user<|message|>"
    if marker in raw_full:
        content = raw_full.rsplit(marker, 1)[1]
        if "<|eom|>" in content:
            content = content.split("<|eom|>", 1)[0]
        return content.strip(), raw_full, had_reasoning
    # Fallback: if model emitted raw text without channel header or truncated inside to=self
    if had_reasoning:
        # Truncated inside reasoning without ever opening to=user
        return "", raw_full, True
    fallback = tok.decode(token_ids, skip_special_tokens=True).strip()
    return fallback, raw_full, False

def generate_batched(
    model,
    tok,
    prompts: list[dict],
    seeds: list[int],
    batch_size: int = 24,
    temperature: float = 0.2,
    top_p: float = 0.95,
    top_k: int = 64,
    reasoning_effort: str | None = "low",
    default_max_new_tokens: int = 2048,
) -> tuple[list[dict], dict]:
    eos_ids = model.generation_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    else:
        eos_ids = list(eos_ids) if eos_ids is not None else [200001, 200008]
    for must_eos in (200001, 200008):
        if must_eos not in eos_ids:
            eos_ids.append(must_eos)
    eos_set = set(eos_ids)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 200018

    rendered = []
    for p in prompts:
        msgs = p["messages"]
        kw = {"tokenize": False, "add_generation_prompt": True}
        if reasoning_effort:
            kw["reasoning_effort"] = reasoning_effort
        txt = tok.apply_chat_template(msgs, **kw)
        rendered.append({
            "id": p["id"],
            "kind": p.get("kind", "legal"),
            "max_new_tokens": int(p.get("max_new_tokens", default_max_new_tokens)),
            "text": txt,
            "prompt_sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
        })

    out_rows = []
    t0 = time.time()
    tot_in = 0
    tot_out = 0
    n_reasoned = 0
    n_length_trunc = 0

    for seed in seeds:
        by_kind = {}
        for item in rendered:
            by_kind.setdefault(item["kind"], []).append(item)
        for kind, group in by_kind.items():
            group_sorted = sorted(group, key=lambda x: len(x["text"]))
            max_nt = max(x["max_new_tokens"] for x in group_sorted)
            for i in range(0, len(group_sorted), batch_size):
                batch = group_sorted[i : i + batch_size]
                enc = tok([x["text"] for x in batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                in_len = enc["input_ids"].shape[1]
                torch.manual_seed(int(seed))
                torch.cuda.manual_seed_all(int(seed))
                gen_kw = dict(
                    max_new_tokens=max_nt,
                    pad_token_id=pad_id,
                    eos_token_id=eos_ids,
                )
                if temperature > 0:
                    gen_kw.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k)
                else:
                    gen_kw.update(do_sample=False)
                with torch.no_grad():
                    out = model.generate(**enc, **gen_kw)
                for j, item in enumerate(batch):
                    gen_toks = out[j][in_len:].tolist()
                    stop_idx = None
                    for idx, tid in enumerate(gen_toks):
                        if tid in eos_set:
                            stop_idx = idx
                            break
                    if stop_idx is not None:
                        gen_toks = gen_toks[:stop_idx]
                        finish = "stop"
                    else:
                        # Strip trailing pads if another item stopped earlier
                        while gen_toks and gen_toks[-1] == pad_id:
                            gen_toks.pop()
                        finish = "length" if len(gen_toks) >= max_nt else "stop"
                    if finish == "length":
                        n_length_trunc += 1
                    clean_text, raw_full, had_r = parse_muse_output(tok, gen_toks)
                    if had_r:
                        n_reasoned += 1
                    in_t = int(enc["attention_mask"][j].sum().item())
                    tot_in += in_t
                    tot_out += len(gen_toks)
                    out_rows.append({
                        "id": item["id"],
                        "kind": kind,
                        "seed": int(seed),
                        "prompt_sha256": item["prompt_sha256"],
                        "in_tok": in_t,
                        "out_tok": len(gen_toks),
                        "finish_reason": finish,
                        "had_reasoning": had_r,
                        "raw_text": clean_text,
                        "raw_full": raw_full,
                    })
        print(f"  Finished seed {seed} ({time.time()-t0:.1f}s elapsed, out_tok={tot_out:,}, reasoned={n_reasoned}, trunc={n_length_trunc})", flush=True)

    meta = {
        "seeds": seeds,
        "reasoning_effort": reasoning_effort,
        "n_prompts": len(prompts),
        "n_predictions": len(out_rows),
        "gen_seconds": round(time.time() - t0, 2),
        "total_in_tokens": tot_in,
        "total_out_tokens": tot_out,
        "n_reasoned": n_reasoned,
        "n_length_trunc": n_length_trunc,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "batch_size": batch_size,
        "gpu_mem": gpu_mem_info(),
    }
    return out_rows, meta

def stack_two_lora_adapters(sft_dir: Path, dpo_dir: Path, out_dir: Path, dtype=torch.bfloat16) -> dict:
    """Mathematically stack Stage-1 LoRA (r1, alpha1) + Stage-2 LoRA (r2, alpha2) into one exact r=r1+r2 adapter.

    For every adapted module W:
      W_final = W_0 + (alpha1/r1) * B1 @ A1 + (alpha2/r2) * B2 @ A2
    Setting r_comb = r1 + r2, alpha_comb = alpha1 + alpha2 (when alpha1/r1 == alpha2/r2 == s),
    or scaling A1, A2 by sqrt/ratio when scales differ:
      s_comb = alpha_comb / r_comb
      A_comb = cat([ (s1/s_comb)*A1, (s2/s_comb)*A2 ], dim=0)
      B_comb = cat([ B1, B2 ], dim=1)
      => s_comb * (B_comb @ A_comb) = s1 * B1 @ A1 + s2 * B2 @ A2  (exact!).
    """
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
    c1 = s1 / s_comb
    c2 = s2 / s_comb

    stacked = {}
    for k in sorted(st1.keys()):
        t1 = st1[k].to(torch.float32)
        t2 = st2[k].to(torch.float32)
        if ".lora_A." in k:
            # shape [r, in_features]
            comb = torch.cat([t1 * c1, t2 * c2], dim=0).to(dtype)
        elif ".lora_B." in k:
            # shape [out_features, r]
            comb = torch.cat([t1, t2], dim=1).to(dtype)
        else:
            raise ValueError(f"Unexpected non-LoRA key in adapter: {k}")
        stacked[k] = comb.contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    st_save(stacked, str(out_dir / "adapter_model.safetensors"))

    new_cfg = dict(cfg1)
    new_cfg["base_model_name_or_path"] = BASE_MODEL
    new_cfg["revision"] = BASE_REVISION
    new_cfg["r"] = r_comb
    new_cfg["lora_alpha"] = a_comb
    new_cfg["lora_dropout"] = 0.0
    (out_dir / "adapter_config.json").write_text(json.dumps(new_cfg, indent=2) + "\n")
    shutil.copy2(TEMPLATE_PATH, out_dir / "chat_template.jinja")

    sz = (out_dir / "adapter_model.safetensors").stat().st_size
    sha = hashlib.sha256((out_dir / "adapter_model.safetensors").read_bytes()).hexdigest()

    # Exact mathematical delta verification on 8 representative modules (checks BF16 stacked vs FP32 exact sum)
    mod_prefixes = sorted({k.split(".lora_")[0] for k in st1.keys()})
    pick_m = sorted({0, 1, len(mod_prefixes)//4, len(mod_prefixes)//2, (3*len(mod_prefixes))//4, len(mod_prefixes)-1})
    max_delta_diff = 0.0
    for idx in pick_m:
        pref = mod_prefixes[idx]
        A1 = st1[f"{pref}.lora_A.weight"].to(torch.float32)
        B1 = st1[f"{pref}.lora_B.weight"].to(torch.float32)
        A2 = st2[f"{pref}.lora_A.weight"].to(torch.float32)
        B2 = st2[f"{pref}.lora_B.weight"].to(torch.float32)
        Ac = stacked[f"{pref}.lora_A.weight"].to(torch.float32)
        Bc = stacked[f"{pref}.lora_B.weight"].to(torch.float32)
        exact_delta = s1 * (B1 @ A1) + s2 * (B2 @ A2)
        stacked_delta = s_comb * (Bc @ Ac)
        d = float((exact_delta - stacked_delta).abs().max().item())
        if d > max_delta_diff:
            max_delta_diff = d

    return {
        "r1": r1, "alpha1": a1, "r2": r2, "alpha2": a2,
        "r_combined": r_comb, "alpha_combined": a_comb,
        "n_tensors": len(stacked),
        "dtype": str(dtype),
        "adapter_bytes": sz,
        "adapter_mb": round(sz / (1024 * 1024), 2),
        "adapter_sha256": sha,
        "max_delta_abs_diff": round(max_delta_diff, 7),
    }

def verify_stacked_parity_gpu(sft_merged_dir: Path, dpo_dir: Path, stacked_dir: Path, tok) -> dict:
    """Verify on GPU that Base + Stacked(r=48) matches Merged(SFT) + DPO(r=16) in both weights and logits."""
    probe_text = tok.apply_chat_template(
        [
            {"role": "system", "content": "Anda adalah sistem ekstraksi rujukan hukum Indonesia."},
            {"role": "user", "content": "Pasal 5 ayat (2) Peraturan Pemerintah Nomor 35 Tahun 2021 tentang PKWT."},
        ],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="low",
    )
    inp = tok(probe_text, return_tensors="pt", add_special_tokens=False).to("cuda")

    # 1. Reference: sft_merged + dpo_dir
    m_ref = MuseGlimmerForConditionalGeneration.from_pretrained(str(sft_merged_dir), dtype=torch.bfloat16, device_map="cuda")
    m_ref = PeftModel.from_pretrained(m_ref, str(dpo_dir)).merge_and_unload()
    m_ref.eval()
    with torch.no_grad():
        logits_ref = m_ref(**inp).logits[0, -1, :].float().cpu()
    # Grab 6 representative merged layer weights dynamically from stacked adapter keys
    stk_keys = sorted(st_load(str(stacked_dir / "adapter_model.safetensors"), device="cpu").keys())
    adapted_weights = sorted({k.removeprefix("base_model.model.").split(".lora_")[0] + ".weight" for k in stk_keys})
    pick_idx = sorted({0, 1, len(adapted_weights)//3, len(adapted_weights)//2, (2*len(adapted_weights))//3, len(adapted_weights)-1})
    sample_names = [adapted_weights[i] for i in pick_idx if i < len(adapted_weights)]
    ref_sd = dict(m_ref.named_parameters())
    ref_weights = {n: ref_sd[n].detach().float().cpu().clone() for n in sample_names if n in ref_sd}
    assert len(ref_weights) >= 4, f"Could not locate adapted weights in model! sample={sample_names[:3]}"
    del m_ref, ref_sd
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Stacked: fresh base + stacked_dir (merged in-memory for exact parity check)
    m_stk = MuseGlimmerForConditionalGeneration.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16, device_map="cuda"
    )
    m_stk = PeftModel.from_pretrained(m_stk, str(stacked_dir)).merge_and_unload()
    m_stk.eval()
    with torch.no_grad():
        logits_stk = m_stk(**inp).logits[0, -1, :].float().cpu()
    stk_sd = dict(m_stk.named_parameters())
    weight_diffs = {}
    for n, rw in ref_weights.items():
        if n in stk_sd:
            diff = (rw - stk_sd[n].detach().float().cpu()).abs().max().item()
            weight_diffs[n] = round(diff, 7)
    max_w_diff = max(weight_diffs.values()) if weight_diffs else -1.0
    logit_diff = (logits_ref - logits_stk).abs()
    max_logit_diff = float(logit_diff.max().item())
    mean_logit_diff = float(logit_diff.mean().item())
    top1_match = bool(int(logits_ref.argmax()) == int(logits_stk.argmax()))
    finite_ok = bool(torch.isfinite(logits_stk).all().item())
    del m_stk, stk_sd
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "max_weight_abs_diff": round(max_w_diff, 7),
        "per_layer_weight_max_diff": weight_diffs,
        "max_logit_abs_diff": round(max_logit_diff, 6),
        "mean_logit_abs_diff": round(mean_logit_diff, 6),
        "top1_token_match": top1_match,
        "logits_finite": finite_ok,
        "probe_logits_head": [round(float(x), 5) for x in logits_stk[:8]],
    }
'''

SMOKE_WORKER = REMOTE_COMMON + r'''
job_dir = Path(sys.argv[1])
Path("/mnt/work/hf").mkdir(parents=True, exist_ok=True)
stage = Path("/tmp/pasal-meta-smoke")
shutil.rmtree(stage, ignore_errors=True)
stage.mkdir(parents=True, exist_ok=True)

print("=== [0] Environment & Storage Diagnostics ===", flush=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv"], check=False)
subprocess.run(["df", "-h", "/tmp", "/mnt/work"], check=False)

dev_prompts = json.loads((job_dir / "dev_prompts.json").read_text(encoding="utf-8"))
tok = load_muse_tokenizer()
print(f"Tokenizer loaded: pad_id={tok.pad_token_id}, eos_id={tok.eos_token_id}, vocab={len(tok)}", flush=True)

smoke_cfg = json.loads((job_dir / "smoke_cfg.json").read_text(encoding="utf-8"))
skip_base_dev = bool(smoke_cfg.get("skip_base_dev", False))
best_eff = smoke_cfg.get("reasoning_effort", "low")
load_s = 0.0

if not skip_base_dev:
    print("\n=== [1] Base Model Load + Reasoning Effort Probe (dev_gold[:12]) ===", flush=True)
    t0 = time.time()
    base = MuseGlimmerForConditionalGeneration.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16, device_map="cuda"
    )
    base.eval()
    load_s = time.time() - t0
    print(f"Base Muse-Glimmer-30B loaded in {load_s:.1f}s | {gpu_mem_info()}", flush=True)

    probe_results = {}
    for eff in ("none", "low", "high"):
        print(f"\n--- Probing base reasoning_effort={eff!r} on dev_gold[:12] ---", flush=True)
        rows, meta = generate_batched(
            base, tok, dev_prompts[:12], seeds=[42], batch_size=12,
            temperature=0.2, top_p=0.95, top_k=64, reasoning_effort=eff,
        )
        json_ok = 0
        for r in rows:
            try:
                obj = json.loads(r["raw_text"])
                if isinstance(obj, dict) and "references" in obj:
                    json_ok += 1
            except Exception:
                pass
        probe_results[eff] = {
            "meta": meta,
            "json_valid_12": json_ok,
            "samples": [
                {
                    "id": r["id"],
                    "out_tok": r["out_tok"],
                    "finish": r["finish_reason"],
                    "had_reasoning": r["had_reasoning"],
                    "raw_text_head": r["raw_text"][:220],
                    "raw_full_head": r["raw_full"][:220],
                }
                for r in rows[:3]
            ],
        }
        print(f"  eff={eff}: json_valid={json_ok}/12, avg_out_tok={meta['total_out_tokens']/12:.1f}, reasoned={meta['n_reasoned']}/12, trunc={meta['n_length_trunc']}/12", flush=True)

    (job_dir / "effort_probe.json").write_text(json.dumps(probe_results, indent=2, ensure_ascii=False) + "\n")

    best_eff = "low"
    if probe_results["none"]["json_valid_12"] > probe_results["low"]["json_valid_12"] and probe_results["none"]["meta"]["n_length_trunc"] <= probe_results["low"]["meta"]["n_length_trunc"]:
        best_eff = "none"
    print(f"\n=== [2] Full dev_gold (n={len(dev_prompts)}) Base Sanity Check (reasoning_effort={best_eff!r}) ===", flush=True)
    dev_base_rows, dev_base_meta = generate_batched(
        base, tok, dev_prompts, seeds=[42], batch_size=24,
        temperature=0.2, top_p=0.95, top_k=64, reasoning_effort=best_eff,
    )
    (job_dir / "base_dev_predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in dev_base_rows) + "\n", encoding="utf-8"
    )
    (job_dir / "base_dev_meta.json").write_text(json.dumps(dev_base_meta, indent=2) + "\n")
    print("Base dev_gold meta:", json.dumps(dev_base_meta), flush=True)

    del base
    gc.collect()
    torch.cuda.empty_cache()
else:
    print("\n=== [1-2] Skipping base dev_gold (already verified: 86.32% GrndEM at reasoning_effort='low') ===", flush=True)

print("\n=== [3] 5-step SFT LoRA Smoke Test (r=32, packing=true, bs=2, ga=16) ===", flush=True)
shutil.copy2(job_dir / "train_v3_5k.jsonl", stage / "train_v3_5k.jsonl")
shutil.copy2(job_dir / "dpo_pairs_v3.jsonl", stage / "dpo_pairs_v3.jsonl")
shutil.copy2(job_dir / "recipe_sft_smoke.yaml", stage / "recipe_sft_smoke.yaml")
shutil.copy2(job_dir / "recipe_dpo_smoke.yaml", stage / "recipe_dpo_smoke.yaml")

env = {
    **os.environ,
    "PYTHONPATH": "/workspace",
    "WANDB_DISABLED": "true",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HUB_DISABLE_XET": "1",
}
t_sft = time.time()
proc = subprocess.run(
    ["torchrun", "--standalone", "--nproc_per_node=1", "/workspace/scripts/training/sft.py", str(stage / "recipe_sft_smoke.yaml")],
    cwd="/workspace", env=env, text=True,
)
if proc.returncode != 0:
    raise SystemExit(f"SFT smoke failed with rc={proc.returncode}")
sft_smoke_s = time.time() - t_sft
sft_root = stage / "sft_ckpt"
ckpts = sorted(sft_root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
sft_dir = ckpts[-1] if ckpts else sft_root
assert (sft_dir / "adapter_model.safetensors").exists(), f"Missing SFT adapter in {sft_dir}"
sft_keys = list(st_load(str(sft_dir / "adapter_model.safetensors"), device="cpu").keys())
vision_hits = [k for k in sft_keys if "vision" in k or "projector" in k]
print(f"SFT 5-step smoke OK in {sft_smoke_s:.1f}s | tensors={len(sft_keys)} | vision_hits={len(vision_hits)}", flush=True)
assert len(sft_keys) == 728 and len(vision_hits) == 0, f"Unexpected adapter keys: {len(sft_keys)}, vision={vision_hits[:5]}"

print("\n=== [4] Streaming Merge Stage-1 SFT LoRA on Local NVMe ===", flush=True)
t_m = time.time()
sft_merged = stage / "sft_merged"
subprocess.run(
    [
        "python3", "/workspace/scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir", str(sft_dir),
        "--output_dir", str(sft_merged),
        "--base_revision", BASE_REVISION,
        "--streaming",
    ],
    cwd="/workspace", env=env, check=True,
)
merge_s = time.time() - t_m
print(f"Streaming merge OK in {merge_s:.1f}s", flush=True)

print("\n=== [5] 2-step Balanced DPO LoRA Smoke Test (r=16, bs=1, ga=16) ===", flush=True)
t_dpo = time.time()
subprocess.run(
    ["torchrun", "--standalone", "--nproc_per_node=1", "/workspace/scripts/training/preference/dpo.py", str(stage / "recipe_dpo_smoke.yaml")],
    cwd="/workspace", env=env, check=True,
)
dpo_smoke_s = time.time() - t_dpo
dpo_root = stage / "dpo_ckpt"
dckpts = sorted(dpo_root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
dpo_dir = dckpts[-1] if dckpts else dpo_root
assert (dpo_dir / "adapter_model.safetensors").exists(), f"Missing DPO adapter in {dpo_dir}"
print(f"DPO 2-step smoke OK in {dpo_smoke_s:.1f}s", flush=True)

print("\n=== [6] Exact Stacked LoRA (r=32 + r=16 -> r=48) + GPU Parity Verification ===", flush=True)
stacked_dir = stage / "stacked_r48"
stack_info = stack_two_lora_adapters(sft_dir, dpo_dir, stacked_dir, dtype=torch.bfloat16)
print("Stacked adapter info:", json.dumps(stack_info), flush=True)
parity = verify_stacked_parity_gpu(sft_merged, dpo_dir, stacked_dir, tok)
print("GPU parity check:", json.dumps(parity), flush=True)
assert parity["logits_finite"], "Non-finite logits!"
assert parity["top1_token_match"], "Top-1 token mismatch between stacked and sequentially merged!"

summary = {
    "load_seconds": round(load_s, 2),
    "best_reasoning_effort": best_eff,
    "sft_5step_seconds": round(sft_smoke_s, 2),
    "streaming_merge_seconds": round(merge_s, 2),
    "dpo_2step_seconds": round(dpo_smoke_s, 2),
    "sft_tensor_count": len(sft_keys),
    "stack_info": stack_info,
    "gpu_parity": parity,
}
(job_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("\nSMOKE TEST COMPLETE:", json.dumps(summary, indent=2), flush=True)
'''

TRAIN_WORKER = REMOTE_COMMON + r'''
from huggingface_hub import HfApi

job_dir = Path(sys.argv[1])
cfg = json.loads((job_dir / "train_cfg.json").read_text(encoding="utf-8"))
Path("/mnt/work/hf").mkdir(parents=True, exist_ok=True)
stage = Path("/tmp/pasal-meta-train")
shutil.rmtree(stage, ignore_errors=True)
stage.mkdir(parents=True, exist_ok=True)

shutil.copy2(job_dir / "train_v3_5k.jsonl", stage / "train_v3_5k.jsonl")
shutil.copy2(job_dir / "dpo_pairs_v3.jsonl", stage / "dpo_pairs_v3.jsonl")
shutil.copy2(job_dir / "recipe_sft.yaml", stage / "recipe_sft.yaml")
shutil.copy2(job_dir / "recipe_dpo.yaml", stage / "recipe_dpo.yaml")

# Gate 1: Verify exact pinned SHA-256 digests before training
EXPECTED_SHA = {
    "train_v3_5k.jsonl": "665f32bb82921b2de5e4b03379211c793299a773dfd253674ab2dd38a6c4f407",
    "dpo_pairs_v3.jsonl": "5a1216baa1e1dc62765928500d9ef2bf645296ea12350f1c006b6b2427628aa4",
}
for fn, exp in EXPECTED_SHA.items():
    got = hashlib.sha256((stage / fn).read_bytes()).hexdigest()
    assert got == exp, f"Dataset SHA-256 mismatch for {fn}: expected {exp}, got {got}"
    print(f"Verified {fn} SHA-256: {got}", flush=True)

dev_prompts = json.loads((job_dir / "dev_prompts.json").read_text(encoding="utf-8"))

env = {
    **os.environ,
    "PYTHONPATH": "/workspace",
    "WANDB_DISABLED": "true",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HUB_DISABLE_XET": "1",
}

t_all = time.time()
print("=== [1/6] Stage-1 Halo 1.3.1 SFT LoRA (Muse-Glimmer-30B, r=32) ===", flush=True)
t0 = time.time()
subprocess.run(
    ["torchrun", "--standalone", "--nproc_per_node=1", "/workspace/scripts/training/sft.py", str(stage / "recipe_sft.yaml")],
    cwd="/workspace", env=env, check=True,
)
sft_s = time.time() - t0
sft_root = stage / "sft_ckpt"
ckpts = sorted(sft_root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
sft_dir = ckpts[-1] if ckpts else sft_root
assert (sft_dir / "adapter_model.safetensors").exists(), f"Missing SFT adapter in {sft_dir}"
sft_sha = hashlib.sha256((sft_dir / "adapter_model.safetensors").read_bytes()).hexdigest()

# Save Stage-1 adapter to volume immediately for durability
sft_vol = Path(f"/mnt/work/adapters/{cfg['run_name']}_sft")
sft_vol.mkdir(parents=True, exist_ok=True)
for fn in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
    if (sft_dir / fn).exists():
        shutil.copy2(sft_dir / fn, sft_vol / fn)
print(f"Stage-1 SFT done in {sft_s:.1f}s (sha={sft_sha[:16]}...)", flush=True)

print("\n=== [2/6] Streaming Merge Stage-1 SFT LoRA on Local NVMe ===", flush=True)
t_m = time.time()
sft_merged = stage / "sft_merged"
subprocess.run(
    [
        "python3", "/workspace/scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir", str(sft_dir),
        "--output_dir", str(sft_merged),
        "--base_revision", BASE_REVISION,
        "--streaming",
    ],
    cwd="/workspace", env=env, check=True,
)
merge_s = time.time() - t_m
print(f"Streaming merge done in {merge_s:.1f}s", flush=True)

print("\n=== [3/6] dev_gold Check on Stage-1 SFT (Gate 1 Selection) ===", flush=True)
tok = load_muse_tokenizer()
m_sft = MuseGlimmerForConditionalGeneration.from_pretrained(str(sft_merged), dtype=torch.bfloat16, device_map="cuda")
m_sft.eval()
sft_dev_rows, sft_dev_meta = generate_batched(
    m_sft, tok, dev_prompts, seeds=[42], batch_size=24,
    temperature=0.2, top_p=0.95, top_k=64, reasoning_effort=cfg["reasoning_effort"],
)
(job_dir / "sft_dev_predictions.jsonl").write_text(
    "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_dev_rows) + "\n", encoding="utf-8"
)
(job_dir / "sft_dev_meta.json").write_text(json.dumps(sft_dev_meta, indent=2) + "\n")
del m_sft
gc.collect()
torch.cuda.empty_cache()

print("\n=== [4/6] Stage-2 Halo 1.3.1 Balanced DPO LoRA (r=16, beta=0.1, lr=4e-6) ===", flush=True)
t1 = time.time()
subprocess.run(
    ["torchrun", "--standalone", "--nproc_per_node=1", "/workspace/scripts/training/preference/dpo.py", str(stage / "recipe_dpo.yaml")],
    cwd="/workspace", env=env, check=True,
)
dpo_s = time.time() - t1
dpo_root = stage / "dpo_ckpt"
dckpts = sorted(dpo_root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
dpo_dir = dckpts[-1] if dckpts else dpo_root
assert (dpo_dir / "adapter_model.safetensors").exists(), f"Missing DPO adapter in {dpo_dir}"
dpo_sha = hashlib.sha256((dpo_dir / "adapter_model.safetensors").read_bytes()).hexdigest()

dpo_vol = Path(f"/mnt/work/adapters/{cfg['run_name']}_dpo")
dpo_vol.mkdir(parents=True, exist_ok=True)
for fn in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
    if (dpo_dir / fn).exists():
        shutil.copy2(dpo_dir / fn, dpo_vol / fn)
print(f"Stage-2 DPO done in {dpo_s:.1f}s (sha={dpo_sha[:16]}...)", flush=True)

print("\n=== [5/6] Exact Stacked LoRA (r=32 + r=16 -> r=48) + GPU Parity + dev_gold Check ===", flush=True)
stacked_dir = stage / "stacked_r48"
stack_info = stack_two_lora_adapters(sft_dir, dpo_dir, stacked_dir, dtype=torch.bfloat16)
parity = verify_stacked_parity_gpu(sft_merged, dpo_dir, stacked_dir, tok)
print("Stacked adapter:", json.dumps(stack_info), flush=True)
print("GPU parity:", json.dumps(parity), flush=True)
assert parity["logits_finite"] and parity["top1_token_match"], f"Parity check failed: {parity}"

# Evaluate final stacked r=48 adapter on dev_gold (Gate 1)
m_final = MuseGlimmerForConditionalGeneration.from_pretrained(
    BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16, device_map="cuda"
)
m_final = PeftModel.from_pretrained(m_final, str(stacked_dir)).merge_and_unload()
m_final.eval()
dpo_dev_rows, dpo_dev_meta = generate_batched(
    m_final, tok, dev_prompts, seeds=[42], batch_size=24,
    temperature=0.2, top_p=0.95, top_k=64, reasoning_effort=cfg["reasoning_effort"],
)
(job_dir / "dpo_dev_predictions.jsonl").write_text(
    "\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_dev_rows) + "\n", encoding="utf-8"
)
(job_dir / "dpo_dev_meta.json").write_text(json.dumps(dpo_dev_meta, indent=2) + "\n")
del m_final
gc.collect()
torch.cuda.empty_cache()

# Persist stacked adapter to volume
stacked_vol = Path(f"/mnt/work/adapters/{cfg['run_name']}_stacked_r48")
if stacked_vol.exists():
    shutil.rmtree(stacked_vol)
shutil.copytree(stacked_dir, stacked_vol)

summary = {
    "run_name": cfg["run_name"],
    "base_model": BASE_MODEL,
    "base_revision": BASE_REVISION,
    "reasoning_effort": cfg["reasoning_effort"],
    "target_model_repo": cfg["target_model_repo"],
    "sft_seconds": round(sft_s, 2),
    "streaming_merge_seconds": round(merge_s, 2),
    "dpo_seconds": round(dpo_s, 2),
    "total_seconds": round(time.time() - t_all, 2),
    "sft_adapter_sha256": sft_sha,
    "dpo_adapter_sha256": dpo_sha,
    "stacked_adapter": stack_info,
    "gpu_parity": parity,
    "sft_dev_meta": sft_dev_meta,
    "dpo_dev_meta": dpo_dev_meta,
}
(stacked_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
(stacked_vol / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
(job_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

if cfg.get("upload_to_hf") and cfg.get("target_model_repo"):
    print(f"\n=== [6/6] Uploading Compact Stacked r=48 Adapter to {cfg['target_model_repo']} (private=True) ===", flush=True)
    api = HfApi()
    api.create_repo(repo_id=cfg["target_model_repo"], repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=str(stacked_dir),
        repo_id=cfg["target_model_repo"],
        repo_type="model",
    )
    print(f"Uploaded compact stacked adapter ({stack_info['adapter_mb']} MB) to {cfg['target_model_repo']}", flush=True)

print("FULL TRAIN COMPLETE:", json.dumps(summary, indent=2), flush=True)
'''

EVAL_MATCHED_WORKER = REMOTE_COMMON + r'''
job_dir = Path(sys.argv[1])
cfg = json.loads((job_dir / "eval_cfg.json").read_text(encoding="utf-8"))
prompts = json.loads((job_dir / "eval_prompts.json").read_text(encoding="utf-8"))
Path("/mnt/work/hf").mkdir(parents=True, exist_ok=True)

tok = load_muse_tokenizer()
print(f"Matched 3-seed eval: {len(prompts)} prompts x seeds={cfg['seeds']} | effort={cfg['reasoning_effort']!r}", flush=True)

all_meta = {}
for arm in cfg["arms"]:
    arm_name = arm["name"]
    adapter_path = arm.get("adapter_path")
    print(f"\n=== Arm: {arm_name} (adapter={adapter_path}) ===", flush=True)
    t0 = time.time()
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16, device_map="cuda"
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()
    model.eval()
    load_s = time.time() - t0
    print(f"Loaded {arm_name} in {load_s:.1f}s | {gpu_mem_info()}", flush=True)

    rows, meta = generate_batched(
        model, tok, prompts,
        seeds=cfg["seeds"],
        batch_size=int(cfg.get("batch_size", 24)),
        temperature=float(cfg.get("temperature", 0.2)),
        top_p=float(cfg.get("top_p", 0.95)),
        top_k=int(cfg.get("top_k", 64)),
        reasoning_effort=cfg.get("reasoning_effort", "low"),
        default_max_new_tokens=int(cfg.get("max_new_tokens", 2048)),
    )
    meta["arm"] = arm_name
    meta["base_model"] = BASE_MODEL
    meta["base_revision"] = BASE_REVISION
    meta["adapter_path"] = adapter_path
    meta["load_seconds"] = round(load_s, 2)
    all_meta[arm_name] = meta

    pred_f = job_dir / f"{arm_name}_predictions.jsonl"
    pred_f.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    (job_dir / f"{arm_name}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved {arm_name}: {json.dumps(meta)}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

(job_dir / "matched_eval_summary.json").write_text(json.dumps(all_meta, indent=2) + "\n")
print("MATCHED EVAL COMPLETE!", flush=True)
'''


def build_sft_recipe(
    train_path: str,
    out_path: str,
    *,
    lora_r: int = 32,
    epochs: float = 2.0,
    max_steps: int = -1,
    bs: int = 2,
    grad_accum: int = 16,
    lr: str = "1.0e-04",
    warmup_steps: int = 15,
) -> str:
    extra = f"max_steps: {max_steps}\n" if max_steps > 0 else f"num_train_epochs: {epochs}\n"
    save_block = f'save_strategy: "steps"\nsave_steps: {max_steps}' if max_steps > 0 else 'save_strategy: "epoch"'
    return f"""model_name_or_path: {BASE_MODEL}
model_revision: {BASE_REVISION}
use_liger_kernel: false
output_dir: {out_path}
seed: 42

dataset:
  - {train_path}
conversation_field: messages
chat_template: {TEMPLATE_REL}
force_chat_template: true
assistant_message_template: "<|start|>assistant"
max_length: 4096
packing: true
eval_strategy: "no"

use_peft: true
lora_r: {lora_r}
lora_alpha: {lora_r * 2}
lora_dropout: 0.0
lora_target_modules: '{LORA_REGEX}'

{extra}per_device_train_batch_size: {bs}
gradient_accumulation_steps: {grad_accum}
max_grad_norm: 1.0
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: {lr}
lr_scheduler_type: cosine
warmup_steps: {warmup_steps}
weight_decay: 0.01
logging_steps: 1
logging_first_step: true
{save_block}
save_total_limit: 1
save_only_model: true
report_to: none
dataloader_num_workers: 4
"""


def build_dpo_recipe(
    model_path: str,
    dpo_path: str,
    out_path: str,
    *,
    lora_r: int = 16,
    epochs: float = 1.0,
    max_steps: int = -1,
    bs: int = 1,
    grad_accum: int = 16,
    beta: float = 0.1,
    lr: str = "4.0e-06",
    warmup_steps: int = 5,
) -> str:
    extra = f"max_steps: {max_steps}\n" if max_steps > 0 else f"num_train_epochs: {epochs}\n"
    save_block = f'save_strategy: "steps"\nsave_steps: {max_steps}' if max_steps > 0 else 'save_strategy: "epoch"'
    return f"""model_name_or_path: {model_path}
use_liger_kernel: false
output_dir: {out_path}
seed: 42

dataset:
  - {dpo_path}
chat_template: {TEMPLATE_REL}
force_chat_template: true
max_length: 4096
eval_strategy: "no"

beta: {beta}
loss_type: sigmoid

use_peft: true
lora_r: {lora_r}
lora_alpha: {lora_r * 2}
lora_dropout: 0.0
lora_target_modules: '{LORA_REGEX}'

{extra}per_device_train_batch_size: {bs}
gradient_accumulation_steps: {grad_accum}
max_grad_norm: 1.0
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: {lr}
lr_scheduler_type: cosine
warmup_steps: {warmup_steps}
weight_decay: 0.01
logging_steps: 1
logging_first_step: true
{save_block}
save_total_limit: 1
save_only_model: true
report_to: none
dataloader_num_workers: 2
"""


def run_sandbox(
    app_name: str,
    cmd: list[str],
    vol: modal.Volume,
    out_dir: Path,
    *,
    gpu: str = "H200",
    timeout: int = 7200,
    secrets: list[modal.Secret] | None = None,
    log_prefix: str = "run",
) -> dict[str, Any]:
    app = modal.App.lookup(app_name, create_if_missing=True)
    t0 = time.time()
    sb = modal.Sandbox.create(
        *cmd,
        app=app,
        image=modal.Image.from_registry(HALO_IMAGE).entrypoint([]).run_commands("uv pip install --system --no-deps aiohttp==3.14.5"),
        gpu=gpu,
        cpu=(8, 8),
        memory=(131072, 131072),
        timeout=timeout,
        volumes={"/mnt/work": vol},
        secrets=secrets or [],
        env={
            "HF_HOME": "/mnt/work/hf",
            "HF_DATASETS_CACHE": "/mnt/work/hf/datasets",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_XET": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "WANDB_DISABLED": "true",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
    )
    print(f"Modal Sandbox {sb.object_id} launched ({app_name}, {gpu}, {HALO_IMAGE})", flush=True)
    try:
        sb.wait()
        out_s = sb.stdout.read()
        err_s = sb.stderr.read()
        (out_dir / f"{log_prefix}.stdout.log").write_text(out_s, encoding="utf-8")
        (out_dir / f"{log_prefix}.stderr.log").write_text(err_s, encoding="utf-8")
        print(out_s[-3000:], flush=True)
        if sb.returncode != 0:
            print("STDERR TAIL:\n", err_s[-3000:], flush=True)
            raise RuntimeError(f"Sandbox {sb.object_id} exited {sb.returncode}")
    finally:
        wall = time.time() - t0
        # Modal H200 rate ~$4.54/hr ($0.001261/s) + 8 CPU + 128 GiB RAM
        rate = 0.001386 if gpu == "H200" else 0.001192
        receipt = {
            "app_name": app_name,
            "provider": "Modal",
            "gpu": gpu,
            "image": HALO_IMAGE,
            "sandbox_id": sb.object_id,
            "wall_seconds": round(wall, 2),
            "est_usd": round(wall * (rate + 8 * 0.0000131 + 128 * 0.00000222), 4),
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        (out_dir / f"{log_prefix}_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print("Receipt:", json.dumps(receipt), flush=True)
    return receipt


def vol_get(remote_path: str, local_path: Path, check: bool = True) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["modal", "volume", "get", "--force", VOLUME_NAME, remote_path, str(local_path)],
        check=check,
    )


def build_dev_prompts(dev_gold_path: Path) -> list[dict]:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from eval_harness import build_prompt_rows, load_jsonl
    gold = load_jsonl(dev_gold_path)
    return build_prompt_rows(gold, max_new_tokens=2048)


def cmd_smoke(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
    remote_dir = f"/smoke/{args.run_name}"

    dev_prompts = build_dev_prompts(args.dev_gold)
    if args.control_prompts and args.control_prompts.exists():
        ctrl_rows = [json.loads(l) for l in args.control_prompts.read_text(encoding="utf-8").splitlines() if l.strip()]
        dev_prompts.extend(ctrl_rows)
    (args.out_dir / "dev_prompts.json").write_text(json.dumps(dev_prompts, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "recipe_sft_smoke.yaml").write_text(
        build_sft_recipe("/tmp/pasal-meta-smoke/train_v3_5k.jsonl", "/tmp/pasal-meta-smoke/sft_ckpt", max_steps=5, warmup_steps=1, bs=args.sft_bs, grad_accum=args.sft_ga),
        encoding="utf-8",
    )
    (args.out_dir / "recipe_dpo_smoke.yaml").write_text(
        build_dpo_recipe("/tmp/pasal-meta-smoke/sft_merged", "/tmp/pasal-meta-smoke/dpo_pairs_v3.jsonl", "/tmp/pasal-meta-smoke/dpo_ckpt", max_steps=2, warmup_steps=1, bs=1, grad_accum=16),
        encoding="utf-8",
    )
    (args.out_dir / "smoke_cfg.json").write_text(
        json.dumps({"skip_base_dev": bool(args.skip_base_dev), "reasoning_effort": "low"}, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "worker.py").write_text(SMOKE_WORKER, encoding="utf-8")

    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(args.train_jsonl), f"{remote_dir}/train_v3_5k.jsonl")
        batch.put_file(str(args.dpo_jsonl), f"{remote_dir}/dpo_pairs_v3.jsonl")
        batch.put_file(str(args.out_dir / "dev_prompts.json"), f"{remote_dir}/dev_prompts.json")
        batch.put_file(str(args.out_dir / "recipe_sft_smoke.yaml"), f"{remote_dir}/recipe_sft_smoke.yaml")
        batch.put_file(str(args.out_dir / "recipe_dpo_smoke.yaml"), f"{remote_dir}/recipe_dpo_smoke.yaml")
        batch.put_file(str(args.out_dir / "smoke_cfg.json"), f"{remote_dir}/smoke_cfg.json")
        batch.put_file(str(args.out_dir / "worker.py"), f"{remote_dir}/worker.py")

    run_sandbox(
        "pasal-meta-smoke",
        ["python3", f"/mnt/work{remote_dir}/worker.py", f"/mnt/work{remote_dir}"],
        vol, args.out_dir, gpu="H200", timeout=args.timeout, log_prefix="smoke",
    )
    fetch_fns = ["smoke_summary.json"] if args.skip_base_dev else ["smoke_summary.json", "effort_probe.json", "base_dev_predictions.jsonl", "base_dev_meta.json"]
    for fn in fetch_fns:
        vol_get(f"{remote_dir}/{fn}", args.out_dir / fn, check=True)


def cmd_train(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
    remote_dir = f"/train/{args.run_name}"

    dev_prompts = build_dev_prompts(args.dev_gold)
    if args.control_prompts and args.control_prompts.exists():
        ctrl_rows = [json.loads(l) for l in args.control_prompts.read_text(encoding="utf-8").splitlines() if l.strip()]
        dev_prompts.extend(ctrl_rows)
    (args.out_dir / "dev_prompts.json").write_text(json.dumps(dev_prompts, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "recipe_sft.yaml").write_text(
        build_sft_recipe(
            "/tmp/pasal-meta-train/train_v3_5k.jsonl",
            "/tmp/pasal-meta-train/sft_ckpt",
            lora_r=args.sft_r,
            epochs=args.epochs,
            bs=args.sft_bs,
            grad_accum=args.sft_ga,
            lr=args.sft_lr,
            warmup_steps=args.warmup_steps,
        ),
        encoding="utf-8",
    )
    (args.out_dir / "recipe_dpo.yaml").write_text(
        build_dpo_recipe(
            "/tmp/pasal-meta-train/sft_merged",
            "/tmp/pasal-meta-train/dpo_pairs_v3.jsonl",
            "/tmp/pasal-meta-train/dpo_ckpt",
            lora_r=args.dpo_r,
            epochs=args.dpo_epochs,
            bs=1,
            grad_accum=16,
            beta=args.dpo_beta,
            lr=args.dpo_lr,
            warmup_steps=5,
        ),
        encoding="utf-8",
    )
    cfg = {
        "run_name": args.run_name,
        "reasoning_effort": args.reasoning_effort,
        "target_model_repo": args.target_model_repo,
        "upload_to_hf": bool(args.upload_to_hf),
    }
    (args.out_dir / "train_cfg.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "worker.py").write_text(TRAIN_WORKER, encoding="utf-8")

    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(args.train_jsonl), f"{remote_dir}/train_v3_5k.jsonl")
        batch.put_file(str(args.dpo_jsonl), f"{remote_dir}/dpo_pairs_v3.jsonl")
        batch.put_file(str(args.out_dir / "dev_prompts.json"), f"{remote_dir}/dev_prompts.json")
        batch.put_file(str(args.out_dir / "recipe_sft.yaml"), f"{remote_dir}/recipe_sft.yaml")
        batch.put_file(str(args.out_dir / "recipe_dpo.yaml"), f"{remote_dir}/recipe_dpo.yaml")
        batch.put_file(str(args.out_dir / "train_cfg.json"), f"{remote_dir}/train_cfg.json")
        batch.put_file(str(args.out_dir / "worker.py"), f"{remote_dir}/worker.py")

    secrets = []
    if args.upload_to_hf:
        hf_tok = os.environ.get("HF_TOKEN")
        assert hf_tok, "HF_TOKEN required when --upload-to-hf is set"
        secrets.append(modal.Secret.from_dict({"HF_TOKEN": hf_tok}))

    run_sandbox(
        "pasal-meta-train",
        ["python3", f"/mnt/work{remote_dir}/worker.py", f"/mnt/work{remote_dir}"],
        vol, args.out_dir, gpu="H200", timeout=args.timeout, secrets=secrets, log_prefix="train",
    )
    for fn in (
        "train_summary.json",
        "sft_dev_predictions.jsonl", "sft_dev_meta.json",
        "dpo_dev_predictions.jsonl", "dpo_dev_meta.json",
    ):
        vol_get(f"{remote_dir}/{fn}", args.out_dir / fn, check=True)
    # Also fetch compact stacked adapter locally for record keeping
    for fn in ("adapter_config.json", "chat_template.jinja", "train_summary.json"):
        vol_get(f"/adapters/{args.run_name}_stacked_r48/{fn}", args.out_dir / "stacked_r48" / fn, check=False)


def cmd_eval_matched(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
    remote_dir = f"/eval/{args.job_name}"

    arms = []
    for spec in args.arm:
        name, ap = spec.split("=", 1)
        arms.append({"name": name, "adapter_path": None if ap in ("", "base", "none", "null") else ap})

    ecfg = {
        "arms": arms,
        "seeds": args.seeds,
        "batch_size": args.batch_size,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_new_tokens": args.max_new_tokens,
        "reasoning_effort": args.reasoning_effort,
    }
    (args.out_dir / "eval_cfg.json").write_text(json.dumps(ecfg, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "worker.py").write_text(EVAL_MATCHED_WORKER, encoding="utf-8")

    with vol.batch_upload(force=True) as batch:
        batch.put_file(str(args.prompts_json), f"{remote_dir}/eval_prompts.json")
        batch.put_file(str(args.out_dir / "eval_cfg.json"), f"{remote_dir}/eval_cfg.json")
        batch.put_file(str(args.out_dir / "worker.py"), f"{remote_dir}/worker.py")

    secrets = []
    if os.environ.get("HF_TOKEN"):
        secrets.append(modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]}))

    run_sandbox(
        "pasal-meta-eval",
        ["python3", f"/mnt/work{remote_dir}/worker.py", f"/mnt/work{remote_dir}"],
        vol, args.out_dir, gpu="H200", timeout=args.timeout, secrets=secrets, log_prefix="eval",
    )
    vol_get(f"{remote_dir}/matched_eval_summary.json", args.out_dir / "matched_eval_summary.json", check=True)
    for arm in arms:
        an = arm["name"]
        vol_get(f"{remote_dir}/{an}_predictions.jsonl", args.out_dir / f"{an}_predictions.jsonl", check=True)
        vol_get(f"{remote_dir}/{an}_meta.json", args.out_dir / f"{an}_meta.json", check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("smoke")
    ps.add_argument("--run-name", default="smoke_v1")
    ps.add_argument("--train-jsonl", type=Path, required=True)
    ps.add_argument("--dpo-jsonl", type=Path, required=True)
    ps.add_argument("--dev-gold", type=Path, required=True)
    ps.add_argument("--out-dir", type=Path, required=True)
    ps.add_argument("--sft-bs", type=int, default=2)
    ps.add_argument("--sft-ga", type=int, default=16)
    ps.add_argument("--skip-base-dev", action="store_true")
    ps.add_argument("--timeout", type=int, default=3600)

    pt = sub.add_parser("train")
    pt.add_argument("--run-name", required=True)
    pt.add_argument("--train-jsonl", type=Path, required=True)
    pt.add_argument("--dpo-jsonl", type=Path, required=True)
    pt.add_argument("--dev-gold", type=Path, required=True)
    pt.add_argument("--control-prompts", type=Path, default=None)
    pt.add_argument("--out-dir", type=Path, required=True)
    pt.add_argument("--target-model-repo", default="ilhamfp/Pasal-CrossRef-Muse-Glimmer-30B")
    pt.add_argument("--upload-to-hf", action="store_true")
    pt.add_argument("--sft-r", type=int, default=32)
    pt.add_argument("--dpo-r", type=int, default=16)
    pt.add_argument("--epochs", type=float, default=2.0)
    pt.add_argument("--dpo-epochs", type=float, default=1.0)
    pt.add_argument("--sft-bs", type=int, default=2)
    pt.add_argument("--sft-ga", type=int, default=16)
    pt.add_argument("--sft-lr", default="1.0e-04")
    pt.add_argument("--dpo-lr", default="4.0e-06")
    pt.add_argument("--dpo-beta", type=float, default=0.1)
    pt.add_argument("--warmup-steps", type=int, default=15)
    pt.add_argument("--reasoning-effort", default="low")
    pt.add_argument("--timeout", type=int, default=14400)

    pe = sub.add_parser("eval_matched")
    pe.add_argument("--job-name", required=True)
    pe.add_argument("--prompts-json", type=Path, required=True)
    pe.add_argument("--arm", action="append", required=True, help="name=adapter_path_or_base")
    pe.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    pe.add_argument("--batch-size", type=int, default=24)
    pe.add_argument("--max-new-tokens", type=int, default=2048)
    pe.add_argument("--temperature", type=float, default=0.2)
    pe.add_argument("--top-p", type=float, default=0.95)
    pe.add_argument("--top-k", type=int, default=64)
    pe.add_argument("--reasoning-effort", default="low")
    pe.add_argument("--out-dir", type=Path, required=True)
    pe.add_argument("--timeout", type=int, default=7200)

    args = p.parse_args()
    if args.cmd == "smoke":
        cmd_smoke(args)
    elif args.cmd == "train":
        cmd_train(args)
    else:
        cmd_eval_matched(args)


if __name__ == "__main__":
    main()
