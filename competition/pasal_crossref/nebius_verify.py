"""Nebius Token Factory cross-scale Nemotron benchmark & verification client for PasalCrossRef.

Uses Nebius Token Factory's OpenAI-compatible API (`NEBIUS_BASE_URL`) to run the 4x larger
flagship sibling `nvidia/Nemotron-3.5-Super-VL` (120B-A12B) against the exact frozen
PasalCrossRef V3 splits (with full token/latency/receipt logging) and provides deterministic
cross-model disagreement verification for Pasal.id editorial review & escalation.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import build_prompt_rows, load_jsonl, score_prediction_list  # noqa: E402
from scorer import score_item  # noqa: E402

DEFAULT_MODEL = "nvidia/Nemotron-3.5-Super-VL"
DEFAULT_BASE_URL = "https://api.tokenfactory.us-north1.nebius.com/v1"


def call_nebius_one(
    prompt_row: dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    enable_thinking: bool = False,
    max_retries: int = 6,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    body: dict[str, Any] = {
        "model": model,
        "messages": prompt_row["messages"],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    payload = json.dumps(body).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "pasal-crossref-nemotron/1.0",
    }
    last_err: str | None = None
    retries = 0
    for attempt in range(max_retries):
        t0 = time.time()
        try:
            req = urllib.request.Request(url, data=payload, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                status = resp.status
                data = json.loads(resp.read().decode("utf-8"))
            lat = time.time() - t0
            choice = data["choices"][0]
            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            usage = data.get("usage") or {}
            return {
                "id": prompt_row["id"],
                "kind": prompt_row.get("kind", "legal"),
                "seed": 42,
                "raw_text": content,
                "finish_reason": choice.get("finish_reason") or "stop",
                "in_tok": int(usage.get("prompt_tokens") or 0),
                "out_tok": int(usage.get("completion_tokens") or 0),
                "reasoning_tok": int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0),
                "latency_s": round(lat, 3),
                "request_id": data.get("id"),
                "http_status": status,
                "retries": retries,
                "error": None,
            }
        except urllib.error.HTTPError as e:
            retries += 1
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="ignore")[:300]
            except Exception:
                pass
            last_err = f"HTTP {e.code}: {err_body}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(min(20.0, 1.5 * (2**attempt)))
                continue
            break
        except Exception as e:
            retries += 1
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(min(15.0, 1.5 * (2**attempt)))
    return {
        "id": prompt_row["id"],
        "kind": prompt_row.get("kind", "legal"),
        "seed": 42,
        "raw_text": "",
        "finish_reason": "error",
        "in_tok": 0,
        "out_tok": 0,
        "reasoning_tok": 0,
        "latency_s": 0.0,
        "request_id": None,
        "http_status": 0,
        "retries": retries,
        "error": last_err,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", action="append", required=True, help="split_name=/path/to/gold.jsonl")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--base-url", default=os.environ.get("NEBIUS_BASE_URL", DEFAULT_BASE_URL))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--enable-thinking", action="store_true", default=False)
    p.add_argument("--input-usd-per-1m", type=float, default=0.50, help="Conservative Nebius Token Factory input USD/1M tok estimate if billing header absent")
    p.add_argument("--output-usd-per-1m", type=float, default=1.50, help="Conservative Nebius Token Factory output USD/1M tok estimate if billing header absent")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    api_key = os.environ.get("NEBIUS_API_KEY", "").strip()
    assert api_key, "NEBIUS_API_KEY environment variable is required"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = args.out_dir / "predictions.jsonl"

    # Resume cleanly if partial predictions already exist
    existing: dict[str, dict[str, Any]] = {}
    if pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("error"):
                    existing[r["id"]] = r

    gold_by_split: dict[str, list[dict[str, Any]]] = {}
    prompts: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for spec in args.gold:
        sp, gp = spec.split("=", 1)
        items = load_jsonl(Path(gp))
        gold_by_split[sp] = items
        for row in build_prompt_rows(items, max_new_tokens=args.max_tokens):
            if row["id"] not in seen_ids:
                seen_ids.add(row["id"])
                prompts.append(row)

    todo = [r for r in prompts if r["id"] not in existing]
    print(f"[nebius] model={args.model} total={len(prompts)} cached={len(existing)} todo={len(todo)} workers={args.workers}", flush=True)

    t_start = time.time()
    results_map = dict(existing)
    if todo:
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(
                    call_nebius_one,
                    row,
                    base_url=args.base_url,
                    api_key=api_key,
                    model=args.model,
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                    enable_thinking=args.enable_thinking,
                ): row["id"]
                for row in todo
            }
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                results_map[res["id"]] = res
                done += 1
                if done % 25 == 0 or done == len(todo):
                    errs = sum(1 for r in results_map.values() if r.get("error"))
                    print(f"  [{done}/{len(todo)}] elapsed={time.time()-t_start:.1f}s errors={errs}", flush=True)

    ordered = [results_map[r["id"]] for r in prompts]
    pred_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n", encoding="utf-8")

    # Score every split
    split_reports: dict[str, Any] = {}
    for sp, items in gold_by_split.items():
        sp_ids = {it["id"] for it in items}
        sp_preds = [r for r in ordered if r["id"] in sp_ids]
        rep, _ = score_prediction_list(items, sp_preds)
        split_reports[sp] = rep
        ov = rep["overall_pooled"]
        rp = rep["representative_slice"] or {}
        hd = rep["hard_slice"] or {}
        print(
            f"[NEBIUS {args.model} | {sp.upper()}] RawJSON={ov['raw_json_valid_pct']:.1f}% "
            f"GrndEM={ov['grounded_exact_pct']:.2f}% SemEM={ov['semantic_exact_pct']:.2f}% "
            f"TgtEM={ov['target_exact_pct']:.2f}% GrndF1={ov['grounded_prf']['f1']:.2f}% "
            f"RepEM={rp.get('grounded_exact_pct', 0):.2f}% HardEM={hd.get('grounded_exact_pct', 0):.2f}% "
            f"FSelf={ov['false_self_links']}",
            flush=True,
        )

    lats = [r["latency_s"] for r in ordered if r.get("latency_s", 0) > 0]
    in_tok = sum(int(r.get("in_tok", 0)) for r in ordered)
    out_tok = sum(int(r.get("out_tok", 0)) for r in ordered)
    http_ok = sum(1 for r in ordered if r.get("http_status") == 200)
    errors = [r for r in ordered if r.get("error")]
    est_usd = (in_tok / 1e6) * args.input_usd_per_1m + (out_tok / 1e6) * args.output_usd_per_1m

    receipt = {
        "provider": "Nebius Token Factory",
        "base_url": args.base_url,
        "model": args.model,
        "enable_thinking": args.enable_thinking,
        "temperature": args.temperature,
        "total_requests": len(ordered),
        "http_200_count": http_ok,
        "error_count": len(errors),
        "total_retries": sum(int(r.get("retries", 0)) for r in ordered),
        "prompt_tokens": in_tok,
        "completion_tokens": out_tok,
        "total_tokens": in_tok + out_tok,
        "wall_seconds": round(time.time() - t_start, 2),
        "latency_p50_s": round(statistics.median(lats), 3) if lats else None,
        "latency_p95_s": round(sorted(lats)[int(0.95 * (len(lats) - 1))], 3) if lats else None,
        "estimated_usd": round(est_usd, 4),
        "pricing_assumption_usd_per_1m": {"input": args.input_usd_per_1m, "output": args.output_usd_per_1m},
        "sample_request_ids": [r["request_id"] for r in ordered[:10] if r.get("request_id")],
        "splits_summary": {
            sp: {
                "n": len(gold_by_split[sp]),
                "raw_json_valid_pct": rep["overall_pooled"]["raw_json_valid_pct"],
                "grounded_exact_pct": rep["overall_pooled"]["grounded_exact_pct"],
                "semantic_exact_pct": rep["overall_pooled"]["semantic_exact_pct"],
                "target_exact_pct": rep["overall_pooled"]["target_exact_pct"],
                "grounded_f1_pct": rep["overall_pooled"]["grounded_prf"]["f1"],
                "hard_em_pct": (rep["hard_slice"] or {}).get("grounded_exact_pct"),
                "rep_em_pct": (rep["representative_slice"] or {}).get("grounded_exact_pct"),
                "false_self_links": rep["overall_pooled"]["false_self_links"],
            }
            for sp, rep in split_reports.items()
        },
    }
    (args.out_dir / "nebius_api_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.out_dir / "nebius_split_reports.json").write_text(json.dumps(split_reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("\nSaved Nebius receipt:", json.dumps({k: v for k, v in receipt.items() if k != "sample_request_ids"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
