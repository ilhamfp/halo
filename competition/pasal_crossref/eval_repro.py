"""Self-contained 3-seed Halo 1.3.1 evaluation script for Pasal-CrossRef-Muse-Glimmer-30B (ft-meta).

Runs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1` on 1x H200 (141 GiB).
Downloads frozen 2026 post-cutoff `test_gold.jsonl`, disjoint 2026 `reserve_gold.jsonl`,
zero-DB live Firecrawl 2026 `firecrawl_live_2026_gold.jsonl`, Firecrawl provenance logs,
and 100 general controls from `ilhamfp/PasalCrossRef-Bench-2026`, verifies SHA-256 digests,
loads `MuseGlimmerForConditionalGeneration` (optionally with stacked PEFT LoRA adapter),
applies Halo's exact `muse-glimmer-reasoning-effort.jinja` template (`reasoning_effort=low`),
parses the native `to=user<|message|>` channel (matching vLLM `--reasoning-parser muse_glimmer`),
and reports grounded EM, semantic EM, target EM, micro-F1, slices, deterministic baselines, and controls.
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

import torch
from huggingface_hub import HfApi, hf_hub_download
from peft import PeftModel
from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR / "controls"))

from baselines import run_prod_extract_citations, run_prod_web_crossref, run_upgraded_regex  # noqa: E402
from eval_harness import build_prompt_rows, load_jsonl, score_prediction_list  # noqa: E402
try:
    from controls.score_controls import score_controls  # noqa: E402
except ImportError:
    from score_controls import score_controls  # noqa: E402

BASE_MODEL = "meta-models/Muse-Glimmer-30B"
BASE_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"

EXPECTED_BENCH_SHA256: dict[str, str] = {
    "dev_gold.jsonl": "3d476fdd58b693d9c38ff84f9e9d3af7b796268a5499cf9d85511cea0bf8ae09",
    "test_gold.jsonl": "9f4f0b3f054212b8c705a8d5a2e3d3e8d11727e1fccf45518ec680dbdf52e794",
    "reserve_gold.jsonl": "ff087c565fe5f793152d6e3371e9f390f7ad44821e374b880022941d154991d3",
    "firecrawl_live_2026_gold.jsonl": "97c41bc8383bc34a8783b171b8adcdd37318f5dcb19d51025222f56e1eed030a",
    "control_prompts.jsonl": "1bba3d86359238d179ce233b89955a2a61593f0187748c3f47dea3e5e8028ae3",
    "control_answers.jsonl": "2f117b4587af0e7c73d762e612addf4eb9f5e900aede1f4bf81ce9558b173a85",
}


def load_chat_template_text(explicit_path: Path | None = None) -> str:
    candidates = []
    if explicit_path:
        candidates.append(explicit_path)
    candidates.extend([
        Path("/workspace/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"),
        Path("jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"),
        SCRIPT_DIR.parent.parent / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
        SCRIPT_DIR / "muse-glimmer-reasoning-effort.jinja",
    ])
    for p in candidates:
        if p.exists():
            return p.read_text(encoding="utf-8")
    # Support reading bundled template inside zipapp (reproduce.pyz)
    import importlib.resources as res
    try:
        return (res.files(__package__ or "eval_repro") / "muse-glimmer-reasoning-effort.jinja").read_text(encoding="utf-8")
    except Exception:
        pass
    import zipfile
    archive = Path(__file__).resolve().parent
    if archive.is_file() and zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            if "muse-glimmer-reasoning-effort.jinja" in zf.namelist():
                return zf.read("muse-glimmer-reasoning-effort.jinja").decode("utf-8")
    raise FileNotFoundError("Could not locate muse-glimmer-reasoning-effort.jinja")


def is_peft_adapter_repo(model_id: str) -> bool:
    p = Path(model_id)
    if p.exists():
        return (p / "adapter_config.json").exists() and not (p / "config.json").exists()
    if model_id == BASE_MODEL:
        return False
    try:
        files = HfApi().list_repo_files(repo_id=model_id, repo_type="model")
        return "adapter_config.json" in files and "config.json" not in files
    except Exception:
        return False


def parse_muse_output(tok, token_ids: list[int]) -> tuple[str, str, bool]:
    raw_full = tok.decode(token_ids, skip_special_tokens=False)
    for sp in ("<|eot|>", "<|end_of_text|>", "<|finetune_right_pad|>"):
        raw_full = raw_full.replace(sp, "")
    had_reasoning = "to=self<|message|>" in raw_full
    marker = "to=user<|message|>"
    if marker in raw_full:
        content = raw_full.rsplit(marker, 1)[1]
        if "<|eom|>" in content:
            content = content.split("<|eom|>", 1)[0]
        return content.strip(), raw_full, had_reasoning
    if had_reasoning:
        return "", raw_full, True
    return tok.decode(token_ids, skip_special_tokens=True).strip(), raw_full, False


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


def run_generation(
    model_path: str,
    adapter_path: str | None,
    prompts: list[dict[str, Any]],
    seeds: list[int],
    batch_size: int,
    temperature: float,
    top_p: float,
    top_k: int,
    reasoning_effort: str = "low",
    base_revision: str = BASE_REVISION,
    chat_template_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.time()
    # Auto-resolve when --model points directly to a compact PEFT adapter repo
    resolved_base = model_path
    resolved_adapter = adapter_path
    if resolved_adapter is None and is_peft_adapter_repo(model_path):
        resolved_adapter = model_path
        resolved_base = BASE_MODEL

    rev_kw = {"revision": base_revision} if (resolved_base == BASE_MODEL and not Path(resolved_base).exists()) else {}
    tok = AutoTokenizer.from_pretrained(resolved_base, **rev_kw)
    tok.chat_template = load_chat_template_text(chat_template_path)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = 200018

    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        resolved_base, dtype=torch.bfloat16, device_map="cuda", **rev_kw
    )
    if resolved_adapter:
        model = PeftModel.from_pretrained(model, resolved_adapter).merge_and_unload()
    model.eval()
    load_s = time.time() - t0

    eos_ids = model.generation_config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else list(eos_ids or [200001, 200008])
    for must_eos in (200001, 200008):
        if must_eos not in eos_ids:
            eos_ids.append(must_eos)
    eos_set = set(eos_ids)
    pad_id = tok.pad_token_id

    rendered = []
    for p in prompts:
        kw = {"tokenize": False, "add_generation_prompt": True}
        if reasoning_effort:
            kw["reasoning_effort"] = reasoning_effort
        txt = tok.apply_chat_template(p["messages"], **kw)
        rendered.append({
            "id": p["id"],
            "kind": p.get("kind", "legal"),
            "max_new_tokens": int(p.get("max_new_tokens", 2048)),
            "text": txt,
            "prompt_sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
        })

    out_rows = []
    t1 = time.time()
    tot_in = tot_out = n_reasoned = n_trunc = 0
    for seed in seeds:
        by_kind: dict[str, list[dict[str, Any]]] = {}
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
                gen_kw = dict(max_new_tokens=max_nt, pad_token_id=pad_id, eos_token_id=eos_ids)
                if temperature > 0:
                    gen_kw.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k)
                else:
                    gen_kw.update(do_sample=False)
                with torch.no_grad():
                    out = model.generate(**enc, **gen_kw)
                for j, item in enumerate(batch):
                    toks = out[j][in_len:].tolist()
                    stop_idx = next((k for k, tid in enumerate(toks) if tid in eos_set), None)
                    if stop_idx is not None:
                        toks = toks[:stop_idx]
                        finish = "stop"
                    else:
                        while toks and toks[-1] == pad_id:
                            toks.pop()
                        finish = "length" if len(toks) >= max_nt else "stop"
                    if finish == "length":
                        n_trunc += 1
                    clean_text, raw_full, had_r = parse_muse_output(tok, toks)
                    if had_r:
                        n_reasoned += 1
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
                        "had_reasoning": had_r,
                        "raw_text": clean_text,
                    })
        print(f"Finished seed {seed} ({time.time()-t1:.1f}s)", flush=True)

    meta = {
        "base_model": resolved_base,
        "base_revision": base_revision,
        "adapter": resolved_adapter,
        "reasoning_effort": reasoning_effort,
        "seeds": seeds,
        "load_seconds": round(load_s, 2),
        "gen_seconds": round(time.time() - t1, 2),
        "total_in_tokens": tot_in,
        "total_out_tokens": tot_out,
        "n_reasoned": n_reasoned,
        "n_length_trunc": n_trunc,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "batch_size": batch_size,
    }
    return out_rows, meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="Base HF repo ID or stacked PEFT adapter repo/path")
    p.add_argument("--adapter", default=None, help="Optional explicit PEFT adapter repo/path")
    p.add_argument("--base-revision", default=BASE_REVISION)
    p.add_argument("--chat-template", type=Path, default=None)
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--bench-repo", default="ilhamfp/PasalCrossRef-Bench-2026")
    p.add_argument("--splits", nargs="+", default=["test", "reserve", "firecrawl_live"], choices=["dev", "test", "reserve", "firecrawl_live"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--include-controls", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
        reasoning_effort=args.reasoning_effort,
        base_revision=args.base_revision,
        chat_template_path=args.chat_template,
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
