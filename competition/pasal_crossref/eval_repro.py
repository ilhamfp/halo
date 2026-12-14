"""Self-contained 3-seed Halo 1.3.1 evaluation script for Pasal-CrossRef-Nemotron-3.5-Lightning (judge-reproducible).

Runs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1` on 1x H200.
Auto-detects whether `--model` is a standalone HF model (base `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`)
or a compact stacked PEFT adapter (`ilhamfp/Pasal-CrossRef-Nemotron-3.5-Lightning`, ~53 MB) and loads natively
via stock `AutoModelForCausalLM(..., trust_remote_code=False)` + `PeftModel.from_pretrained(...).merge_and_unload()`.

Downloads frozen 2026 post-cutoff `test_gold.jsonl` (334), `reserve_gold.jsonl` (105),
`firecrawl_live_2026_gold.jsonl` (48), and 100 general controls from `ilhamfp/PasalCrossRef-Bench-2026`,
verifies SHA-256 digests, runs 3-seed BF16 inference with `enable_thinking=False`, and scores all slices.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import requests
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR / "controls"))

from baselines import run_prod_extract_citations, run_prod_web_crossref, run_upgraded_regex  # noqa: E402
from eval_harness import build_prompt_rows, load_jsonl, score_prediction_list  # noqa: E402
try:
    from controls.score_controls import score_controls  # noqa: E402
except ImportError:
    from score_controls import score_controls  # noqa: E402

BASE_MODEL_DEFAULT = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"

EXPECTED_BENCH_SHA256: dict[str, str] = {
    "dev_gold.jsonl": "3d476fdd58b693d9c38ff84f9e9d3af7b796268a5499cf9d85511cea0bf8ae09",
    "test_gold.jsonl": "9f4f0b3f054212b8c705a8d5a2e3d3e8d11727e1fccf45518ec680dbdf52e794",
    "reserve_gold.jsonl": "ff087c565fe5f793152d6e3371e9f390f7ad44821e374b880022941d154991d3",
    "firecrawl_live_2026_gold.jsonl": "97c41bc8383bc34a8783b171b8adcdd37318f5dcb19d51025222f56e1eed030a",
    "control_prompts.jsonl": "1bba3d86359238d179ce233b89955a2a61593f0187748c3f47dea3e5e8028ae3",
    "control_answers.jsonl": "2f117b4587af0e7c73d762e612addf4eb9f5e900aede1f4bf81ce9558b173a85",
}


def fetch_bench(repo_id: str, cache_dir: Path, splits: list[str]) -> dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    split_files = {
        "dev": "dev_gold.jsonl",
        "test": "test_gold.jsonl",
        "reserve": "reserve_gold.jsonl",
        "firecrawl_live": "firecrawl_live_2026_gold.jsonl",
    }
    files = [split_files[s] for s in splits if s in split_files] + [
        "control_prompts.jsonl",
        "control_answers.jsonl",
    ]
    optional = ["firecrawl_test_2026.json", "firecrawl_reserve_2026.json"]
    paths: dict[str, Path] = {}
    for fn in files:
        p = Path(hf_hub_download(repo_id=repo_id, filename=fn, repo_type="dataset"))
        if fn in EXPECTED_BENCH_SHA256 and EXPECTED_BENCH_SHA256[fn]:
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            assert got == EXPECTED_BENCH_SHA256[fn], f"SHA-256 mismatch on {fn}: {got}"
        paths[fn] = p
    for fn in optional:
        try:
            paths[fn] = Path(hf_hub_download(repo_id=repo_id, filename=fn, repo_type="dataset"))
        except Exception:
            pass
    return paths


def resolve_local_repo(repo_or_path: str) -> str:
    if Path(repo_or_path).exists():
        return repo_or_path
    try:
        return snapshot_download(repo_id=repo_or_path, ignore_patterns=["sft_adapter/*", "dpo_adapter/*"])
    except Exception as exc:
        print(f"[eval_repro] snapshot_download fallback for {repo_or_path}: {exc}", flush=True)
        dst_dir = Path("/tmp/pasal-crossref-nemotron/model_cache") / repo_or_path.replace("/", "__")
        dst_dir.mkdir(parents=True, exist_ok=True)
        api_l = HfApi()
        tok_h = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get("HF_TOKEN") else {}
        for fn in api_l.list_repo_files(repo_id=repo_or_path, repo_type="model"):
            if fn.startswith(("sft_adapter/", "dpo_adapter/")) or fn == ".gitattributes":
                continue
            out_p = dst_dir / fn
            if out_p.exists() and out_p.stat().st_size > 0:
                continue
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with requests.get(f"https://huggingface.co/{repo_or_path}/resolve/main/{fn}", headers=tok_h, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(out_p, "wb") as f:
                    for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
        return str(dst_dir)


def apply_router_bias_sidecar(model: Any, adapter_dir: Path) -> int:
    import re
    import torch
    bias_path = adapter_dir / "router_balancing_biases.pt"
    if not bias_path.exists():
        return 0
    raw = torch.load(str(bias_path), map_location="cpu", weights_only=False)
    flat: dict[str, torch.Tensor] = {}

    def walk(obj: Any, prefix: str = "") -> None:
        if isinstance(obj, torch.Tensor):
            flat[prefix] = obj
        elif isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{prefix}.{k}" if prefix else str(k))

    walk(raw)
    sd = dict(model.named_buffers())
    sd.update(dict(model.named_parameters()))
    applied = 0
    for bk, bv in flat.items():
        m = re.search(r"layers\.(\d+)\.mixer", bk)
        target_suffix = f"layers.{m.group(1)}.mixer.gate.e_score_correction_bias" if m else bk
        for mk, mv in sd.items():
            if mv.shape == bv.shape and (mk == bk or mk.endswith(target_suffix) or mk.endswith(bk)):
                mv.data.copy_(bv.to(device=mv.device, dtype=mv.dtype))
                applied += 1
                break
    return applied


def patch_nemotron_experts_grouped_mm(model: Any) -> int:
    """Replace NemotronHExperts Python per-expert loop with pure PyTorch torch._grouped_mm (~3x faster decode, 0 extra VRAM)."""
    import torch
    if not hasattr(torch, "_grouped_mm") or not torch.cuda.is_available():
        return 0
    layers = getattr(getattr(model, "model", None), "layers", None) or getattr(getattr(model, "backbone", None), "layers", None)
    if layers is None:
        return 0
    count = 0
    for layer in layers:
        mixer = getattr(layer, "mixer", None)
        experts = getattr(mixer, "experts", None)
        if experts is None or type(experts).__name__ != "NemotronHExperts":
            continue
        experts.up_proj.data = experts.up_proj.data.transpose(1, 2).contiguous()
        experts.down_proj.data = experts.down_proj.data.transpose(1, 2).contiguous()
        num_experts = int(experts.up_proj.shape[0])
        act_fn = experts.act_fn

        def make_fwd(exp_mod: Any, n_exp: int, afn: Any) -> Any:
            def fast_forward(hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
                k_top = top_k_index.shape[1]
                flat_exp = top_k_index.reshape(-1)
                flat_w = top_k_weights.reshape(-1)
                order = torch.argsort(flat_exp, stable=False)
                sorted_exp = flat_exp[order]
                tok_idx = order // k_top
                x = hidden_states[tok_idx]
                counts = torch.bincount(sorted_exp, minlength=n_exp)
                offs = counts.cumsum(0, dtype=torch.int32)
                h = torch._grouped_mm(x, exp_mod.up_proj, offs=offs)
                h = afn(h).to(x.dtype)
                y = torch._grouped_mm(h, exp_mod.down_proj, offs=offs)
                y = (y.float() * flat_w[order].unsqueeze(-1).float()).to(hidden_states.dtype)
                out = torch.zeros_like(hidden_states)
                out.index_add_(0, tok_idx, y)
                return out
            return fast_forward

        experts.forward = make_fwd(experts, num_experts, act_fn)
        count += 1
    return count


def load_model_and_tokenizer(
    model_path: str,
    adapter_path: str | None = None,
    use_router_bias: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local_path = Path(resolve_local_repo(model_path))
    is_adapter_repo = (local_path / "adapter_config.json").exists() and not (local_path / "config.json").exists()

    if is_adapter_repo:
        acfg = json.loads((local_path / "adapter_config.json").read_text(encoding="utf-8"))
        base_id = acfg.get("base_model_name_or_path") or BASE_MODEL_DEFAULT
        resolved_adapter = str(local_path)
        resolved_base = resolve_local_repo(base_id)
    else:
        resolved_base = str(local_path)
        resolved_adapter = resolve_local_repo(adapter_path) if adapter_path else None

    tok = AutoTokenizer.from_pretrained(resolved_base, trust_remote_code=False)
    tok.padding_side = "left"
    if "<unk>" in tok.get_vocab():
        tok.pad_token = "<unk>"
    elif tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        resolved_base,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=False,
    )
    bias_applied = 0
    if resolved_adapter:
        model = PeftModel.from_pretrained(model, resolved_adapter).merge_and_unload()
        if use_router_bias:
            bias_applied = apply_router_bias_sidecar(model, Path(resolved_adapter))
    grouped_mm_layers = patch_nemotron_experts_grouped_mm(model)
    model.eval()
    return model, tok, {
        "resolved_base": resolved_base,
        "resolved_adapter": resolved_adapter,
        "bias_tensors_applied": bias_applied,
        "grouped_mm_layers": grouped_mm_layers,
    }


def run_generation(
    model_path: str,
    adapter_path: str | None,
    prompts: list[dict[str, Any]],
    seeds: list[int],
    batch_size: int,
    temperature: float,
    top_p: float,
    top_k: int,
    use_router_bias: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch
    t0 = time.time()
    model, tok, load_info = load_model_and_tokenizer(model_path, adapter_path, use_router_bias=use_router_bias)
    load_s = time.time() - t0

    rendered = []
    for p in prompts:
        txt = tok.apply_chat_template(
            p["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        rendered.append({
            "id": p["id"],
            "kind": p.get("kind", "legal"),
            "max_new_tokens": int(p.get("max_new_tokens", 2048)),
            "text": txt,
            "prompt_sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
        })

    eos_ids = model.generation_config.eos_token_id
    if eos_ids is None:
        eos_ids = tok.eos_token_id
    eos_set = set(eos_ids) if isinstance(eos_ids, (list, tuple)) else {int(eos_ids)}

    out_rows = []
    t1 = time.time()
    tot_in = tot_out = 0
    for seed in seeds:
        by_kind: dict[str, list[dict[str, Any]]] = {}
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
                gen_kw: dict[str, Any] = dict(
                    max_new_tokens=max_nt,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=eos_ids,
                )
                if temperature > 0:
                    gen_kw.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k)
                else:
                    gen_kw.update(do_sample=False)
                with torch.no_grad():
                    out = model.generate(**enc, **gen_kw)
                for j, item in enumerate(batch):
                    toks = out[j][in_len:].tolist()
                    stop_idx = next((idx for idx, tid in enumerate(toks) if tid in eos_set), None)
                    if stop_idx is not None:
                        toks = toks[:stop_idx]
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
        print(f"Finished seed {seed} ({time.time()-t1:.1f}s)", flush=True)

    meta = {
        "model": model_path,
        "adapter": adapter_path,
        **load_info,
        "enable_thinking": False,
        "seeds": seeds,
        "load_seconds": round(load_s, 2),
        "gen_seconds": round(time.time() - t1, 2),
        "total_in_tokens": tot_in,
        "total_out_tokens": tot_out,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "batch_size": batch_size,
    }
    return out_rows, meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="HF repo ID (base or stacked PEFT adapter) or local path")
    p.add_argument("--adapter", default=None, help="Optional PEFT adapter path if --model is the base")
    p.add_argument("--bench-repo", default="ilhamfp/PasalCrossRef-Bench-2026")
    p.add_argument("--splits", nargs="+", default=["test", "reserve", "firecrawl_live"], choices=["dev", "test", "reserve", "firecrawl_live"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--use-router-bias", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--include-controls", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    bench = fetch_bench(args.bench_repo, args.out_dir / "bench_cache", args.splits)
    split_files = {
        "dev": "dev_gold.jsonl",
        "test": "test_gold.jsonl",
        "reserve": "reserve_gold.jsonl",
        "firecrawl_live": "firecrawl_live_2026_gold.jsonl",
    }
    gold_by_split = {sp: load_jsonl(bench[split_files[sp]]) for sp in args.splits}
    prompts = []
    for sp in args.splits:
        prompts.extend(build_prompt_rows(gold_by_split[sp], max_new_tokens=args.max_new_tokens))
    if args.include_controls:
        prompts.extend(load_jsonl(bench["control_prompts.jsonl"]))

    preds, meta = run_generation(
        args.model, args.adapter, prompts, args.seeds, args.batch_size,
        args.temperature, args.top_p, args.top_k, use_router_bias=args.use_router_bias,
    )
    (args.out_dir / "predictions.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in preds) + "\n", encoding="utf-8"
    )

    report: dict[str, Any] = {"runtime": meta, "splits": {}}
    for sp in args.splits:
        fc_works = None
        fc_key = f"firecrawl_{sp}_2026.json"
        if fc_key in bench:
            fc_data = json.loads(bench[fc_key].read_text())
            fc_works = {int(r["work_id"]) for r in fc_data.get("records", []) if r.get("verified")}
        rep, _ = score_prediction_list(gold_by_split[sp], preds, firecrawl_verified_works=fc_works)
        h_rep, _ = score_prediction_list(gold_by_split[sp], preds, firecrawl_verified_works=fc_works, hybrid_fast_neg=True)
        det_baselines: dict[str, Any] = {}
        for bname, bfn in (
            ("prod_extract_citations", run_prod_extract_citations),
            ("prod_web_crossref", run_prod_web_crossref),
            ("upgraded_regex", run_upgraded_regex),
        ):
            b_preds = [{"id": it["id"], "seed": 0, "raw_text": bfn(it)} for it in gold_by_split[sp]]
            brep, _ = score_prediction_list(gold_by_split[sp], b_preds, firecrawl_verified_works=fc_works)
            det_baselines[bname] = brep["overall_pooled"]
        report["splits"][sp] = {"standalone": rep, "hybrid": h_rep, "deterministic_baselines": det_baselines}

    if args.include_controls:
        ctrl_preds = [r for r in preds if r.get("kind") == "general_control"]
        report["general_controls"] = score_controls(bench["control_answers.jsonl"], ctrl_preds)

    (args.out_dir / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for sp in args.splits:
        ov = report["splits"][sp]["standalone"]["overall_pooled"]
        rp = report["splits"][sp]["standalone"]["representative_slice"]
        hd = report["splits"][sp]["standalone"]["hard_slice"]
        rx = report["splits"][sp]["deterministic_baselines"]["upgraded_regex"]
        print(
            f"[{sp.upper()}] RawJSON={ov['raw_json_valid_pct']:.1f}% "
            f"GrndEM={ov['grounded_exact_pct']:.2f}% SemEM={ov['semantic_exact_pct']:.2f}% "
            f"TgtEM={ov['target_exact_pct']:.2f}% GrndF1={ov['grounded_prf']['f1']:.2f}% "
            f"RepEM={(rp['grounded_exact_pct'] if rp else 0):.2f}% HardEM={(hd['grounded_exact_pct'] if hd else 0):.2f}% "
            f"RegexEM={rx['grounded_exact_pct']:.2f}% FSelf={ov['false_self_links']}"
        )


if __name__ == "__main__":
    main()
