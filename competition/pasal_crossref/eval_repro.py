"""Self-contained 3-seed Halo 1.3.1 evaluation script for Pasal-CrossRef-Ministral-3-14B (judge-reproducible).

Runs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1` on 1x H200 (141 GB).
Loads `Mistral3ForConditionalGeneration` (and automatically wraps `PeftModel.from_pretrained`
when `--model` is a PEFT adapter repo/dir such as `ilhamfp/Pasal-CrossRef-Ministral-3-14B`
or when `--adapter` is explicitly passed).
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

import requests
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from peft import PeftModel
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR / "controls"))

from baselines import run_prod_extract_citations, run_prod_web_crossref, run_upgraded_regex  # noqa: E402
from eval_harness import build_prompt_rows, load_jsonl, score_prediction_list  # noqa: E402
try:
    from controls.score_controls import score_controls  # noqa: E402
except ImportError:
    from score_controls import score_controls  # noqa: E402

DEFAULT_BASE_MODEL = "mistralai/Ministral-3-14B-Instruct-2512-BF16"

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


def _download_repo(repo_id: str) -> str:
    if Path(repo_id).exists():
        return repo_id
    try:
        return snapshot_download(repo_id=repo_id, ignore_patterns=["sft_adapter/*", "dpo_adapter/*"])
    except Exception as exc:
        print(f"[eval_repro] snapshot_download fallback for {repo_id}: {exc}", flush=True)
        dst_dir = Path("/tmp/pasal_mistral/model_cache") / repo_id.replace("/", "__")
        dst_dir.mkdir(parents=True, exist_ok=True)
        api_l = HfApi()
        tok_h = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"} if os.environ.get("HF_TOKEN") else {}
        for fn in api_l.list_repo_files(repo_id=repo_id, repo_type="model"):
            if fn.startswith(("sft_adapter/", "dpo_adapter/")) or fn == ".gitattributes":
                continue
            out_p = dst_dir / fn
            if out_p.exists() and out_p.stat().st_size > 0:
                continue
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with requests.get(f"https://huggingface.co/{repo_id}/resolve/main/{fn}", headers=tok_h, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(out_p, "wb") as f:
                    for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
        return str(dst_dir)


def resolve_base_and_adapter(model_arg: str, adapter_arg: str | None) -> tuple[str, str | None]:
    """Detect whether model_arg is a PEFT adapter repo/dir or a full base model."""
    if adapter_arg:
        return _download_repo(model_arg), _download_repo(adapter_arg)
    local_dir = Path(_download_repo(model_arg))
    acfg = local_dir / "adapter_config.json"
    if acfg.exists() and not (local_dir / "config.json").exists():
        cfg = json.loads(acfg.read_text(encoding="utf-8"))
        base_id = cfg.get("base_model_name_or_path") or DEFAULT_BASE_MODEL
        return _download_repo(base_id), str(local_dir)
    return str(local_dir), None


def run_generation(
    model_path: str,
    adapter_path: str | None,
    prompts: list[dict[str, Any]],
    seeds: list[int],
    batch_size: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.time()
    base_dir, resolved_adapter = resolve_base_and_adapter(model_path, adapter_path)
    tok = AutoTokenizer.from_pretrained(base_dir)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = Mistral3ForConditionalGeneration.from_pretrained(base_dir, dtype=torch.bfloat16, device_map="cuda")
    if resolved_adapter:
        model = PeftModel.from_pretrained(model, resolved_adapter).merge_and_unload()
    model.eval()
    load_s = time.time() - t0

    rendered = []
    for p in prompts:
        msgs = p["messages"]
        assert msgs and msgs[0].get("role") == "system", f"Explicit system message required (id={p['id']})"
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        rendered.append({
            "id": p["id"],
            "kind": p.get("kind", "legal"),
            "max_new_tokens": int(p.get("max_new_tokens", 2048)),
            "text": txt,
            "prompt_sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
        })
    add_special = not (tok.bos_token and rendered and rendered[0]["text"].startswith(tok.bos_token))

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
                enc = tok(
                    [x["text"] for x in batch],
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=add_special,
                ).to("cuda")
                in_len = enc["input_ids"].shape[1]
                torch.manual_seed(int(seed))
                torch.cuda.manual_seed_all(int(seed))
                gen_kw = dict(max_new_tokens=max_nt, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                if temperature > 0:
                    gen_kw.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k)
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
        print(f"Finished seed {seed} ({time.time()-t1:.1f}s)", flush=True)

    meta = {
        "model": model_path,
        "adapter": resolved_adapter,
        "seeds": seeds,
        "load_seconds": round(load_s, 2),
        "gen_seconds": round(time.time() - t1, 2),
        "total_in_tokens": tot_in,
        "total_out_tokens": tot_out,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "batch_size": batch_size,
        "add_special_tokens": add_special,
    }
    return out_rows, meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="HF repo ID (base or stacked PEFT adapter) or local path")
    p.add_argument("--adapter", default=None, help="Optional explicit PEFT adapter path")
    p.add_argument("--bench-repo", default="ilhamfp/PasalCrossRef-Bench-2026")
    p.add_argument("--splits", nargs="+", default=["test", "reserve", "firecrawl_live"], choices=["dev", "test", "reserve", "firecrawl_live"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=64)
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
        args.temperature, args.top_p, args.top_k,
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
