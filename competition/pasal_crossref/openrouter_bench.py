"""Reproducible Cross-Family Frontier Baseline & Cost-Pareto Runner via OpenRouter.

Evaluates Frontier models from distinct model labs through OpenRouter's unified
OpenAI-compatible endpoint (`https://openrouter.ai/api/v1/chat/completions`) on
the frozen, SHA-256-verified PasalCrossRef 2026 benchmark (`ilhamfp/PasalCrossRef-Bench-2026`),
logging per-request OpenRouter generation receipts (`openrouter_id`, `provider`,
`prompt_tokens`, `completion_tokens`, exact USD `cost_usd`, `latency_ms`, `prompt_sha256`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import build_prompt_rows, load_jsonl, score_prediction_list  # noqa: E402

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def call_openrouter(
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    timeout: int = 120,
    max_retries: int = 5,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "usage": {"include": True},
    }
    if any(k in model for k in ("deepseek-v3.2", "claude-sonnet-4.6")):
        payload["reasoning"] = {"enabled": False}

    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://pasal.id",
        "X-Title": "PasalCrossRef-Ministral-Halo-Competition",
    }

    last_err = None
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        req = urllib.request.Request(OPENROUTER_URL, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = resp.status
                raw_resp = resp.read().decode("utf-8")
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                data = json.loads(raw_resp)
                if "error" in data:
                    raise RuntimeError(f"OpenRouter API error: {data['error']}")
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = msg.get("content") or ""
                usage = data.get("usage") or {}
                return {
                    "ok": True,
                    "http_status": status,
                    "openrouter_id": data.get("id"),
                    "requested_model": model,
                    "served_model": data.get("model") or model,
                    "provider": data.get("provider"),
                    "finish_reason": choice.get("finish_reason"),
                    "in_tok": int(usage.get("prompt_tokens") or 0),
                    "out_tok": int(usage.get("completion_tokens") or 0),
                    "total_tok": int(usage.get("total_tokens") or 0),
                    "cost_usd": float(usage.get("cost") or 0.0),
                    "latency_ms": latency_ms,
                    "raw_text": content,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            last_err = f"HTTP {e.code}: {err_body}"
            if e.code == 400 and "reasoning" in payload:
                payload.pop("reasoning", None)
                body = json.dumps(payload).encode("utf-8")
                continue
            if e.code == 429:
                time.sleep(min(10.0 * (attempt + 1), 65.0))
                continue
            if e.code in (500, 502, 503, 504):
                time.sleep(min(2.0 ** attempt, 20.0))
                continue
            break
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(min(2.0 ** attempt, 15.0))

    return {
        "ok": False,
        "http_status": 0,
        "openrouter_id": None,
        "requested_model": model,
        "served_model": model,
        "provider": None,
        "finish_reason": "error",
        "in_tok": 0,
        "out_tok": 0,
        "total_tok": 0,
        "cost_usd": 0.0,
        "latency_ms": 0.0,
        "raw_text": "",
        "error": last_err,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def run_model_on_prompts(
    api_key: str,
    model: str,
    prompts: list[dict[str, Any]],
    out_dir: Path,
    *,
    concurrency: int = 10,
    rpm: float = 0.0,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    budget_cap_usd: float = 5.0,
) -> dict[str, Any]:
    slug = model.replace("/", "__").replace(":", "_")
    pred_path = out_dir / f"{slug}_predictions.jsonl"
    receipt_path = out_dir / f"{slug}_receipts.jsonl"

    done_by_id: dict[str, dict[str, Any]] = {}
    receipts_by_id: dict[str, dict[str, Any]] = {}
    if pred_path.exists():
        for line in pred_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("ok", True) and row.get("openrouter_id"):
                    done_by_id[row["id"]] = row
    if receipt_path.exists():
        for line in receipt_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("ok", True) and row.get("openrouter_id"):
                    receipts_by_id[row["id"]] = row

    todo = [p for p in prompts if p["id"] not in done_by_id]
    spent_usd = sum(float(r.get("cost_usd") or 0.0) for r in receipts_by_id.values())
    lock = threading.Lock()
    rate_lock = threading.Lock()
    next_slot = time.monotonic()
    min_interval = (60.0 / rpm) if rpm > 0 else 0.0
    stop_flag = False
    t_start = time.time()

    def _work(p: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any]] | None:
        nonlocal spent_usd, stop_flag, next_slot
        with lock:
            if stop_flag:
                return None
        if min_interval > 0:
            with rate_lock:
                now = time.monotonic()
                wait = next_slot - now
                if wait > 0:
                    next_slot += min_interval
                else:
                    next_slot = now + min_interval
            if wait > 0:
                time.sleep(wait)
        msgs = p["messages"]
        psha = hashlib.sha256(json.dumps(msgs, ensure_ascii=False).encode("utf-8")).hexdigest()
        res = call_openrouter(api_key, model, msgs, temperature=temperature, max_tokens=max_tokens, max_retries=8)
        pred_row = {
            "id": p["id"],
            "kind": p.get("kind", "legal"),
            "split": p.get("split", "unknown"),
            "seed": 42,
            "ok": res["ok"],
            "openrouter_id": res["openrouter_id"],
            "requested_model": model,
            "served_model": res["served_model"],
            "provider": res["provider"],
            "prompt_sha256": psha,
            "in_tok": res["in_tok"],
            "out_tok": res["out_tok"],
            "cost_usd": res["cost_usd"],
            "latency_ms": res["latency_ms"],
            "finish_reason": res["finish_reason"],
            "raw_text": res["raw_text"],
            "error": res.get("error"),
        }
        rec_row = {k: v for k, v in pred_row.items() if k != "raw_text"}
        rec_row["timestamp_utc"] = res["timestamp_utc"]
        rec_row["http_status"] = res["http_status"]
        rec_row["response_sha256"] = hashlib.sha256((res["raw_text"] or "").encode("utf-8")).hexdigest()
        with lock:
            spent_usd += float(res["cost_usd"] or 0.0)
            if spent_usd >= budget_cap_usd:
                stop_flag = True
        return p["id"], pred_row, rec_row

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = [ex.submit(_work, p) for p in todo]
            done_n = 0
            for fut in concurrent.futures.as_completed(futs):
                out = fut.result()
                if out is None:
                    continue
                pid, pred_row, rec_row = out
                done_by_id[pid] = pred_row
                receipts_by_id[pid] = rec_row
                done_n += 1
                if done_n % 50 == 0 or done_n == len(todo):
                    print(f"  [{model}] {done_n}/{len(todo)} done (cost=${spent_usd:.4f}, {time.time()-t_start:.1f}s)", flush=True)

    ordered_preds = [done_by_id[p["id"]] for p in prompts if p["id"] in done_by_id]
    ordered_recs = [receipts_by_id[p["id"]] for p in prompts if p["id"] in receipts_by_id]
    pred_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered_preds) + "\n", encoding="utf-8")
    receipt_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered_recs) + "\n", encoding="utf-8")

    ok_recs = [r for r in ordered_recs if r.get("ok")]
    total_cost = sum(float(r.get("cost_usd") or 0.0) for r in ok_recs)
    latencies = sorted(float(r.get("latency_ms") or 0.0) for r in ok_recs)
    providers: dict[str, int] = {}
    for r in ok_recs:
        pv = str(r.get("provider") or "unknown")
        providers[pv] = providers.get(pv, 0) + 1

    return {
        "model": model,
        "slug": slug,
        "n_requested": len(prompts),
        "n_ok": len(ok_recs),
        "n_errors": len(ordered_recs) - len(ok_recs),
        "total_in_tokens": sum(int(r.get("in_tok") or 0) for r in ok_recs),
        "total_out_tokens": sum(int(r.get("out_tok") or 0) for r in ok_recs),
        "total_cost_usd": round(total_cost, 6),
        "usd_per_1k_articles": round(1000.0 * total_cost / max(1, len(ok_recs)), 4),
        "median_latency_ms": round(latencies[len(latencies) // 2], 1) if latencies else 0.0,
        "p95_latency_ms": round(latencies[int(0.95 * len(latencies))], 1) if latencies else 0.0,
        "providers": providers,
        "temperature": temperature,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bench-repo", default="ilhamfp/PasalCrossRef-Bench-2026")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument(
        "--models",
        nargs="+",
        default=[
            "mistralai/ministral-14b-2512",
            "mistralai/mistral-large-2512",
            "deepseek/deepseek-v3.2",
            "anthropic/claude-haiku-4.5",
            "openai/gpt-4.1",
        ],
    )
    p.add_argument("--splits", nargs="+", default=["test", "reserve", "firecrawl_live"])
    p.add_argument("--concurrency", type=int, default=10)
    p.add_argument("--rpm", type=float, default=0.0)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--budget-per-model", type=float, default=5.0)
    args = p.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    assert api_key, "OPENROUTER_API_KEY environment variable is required"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    split_files = {
        "dev": "dev_gold.jsonl",
        "test": "test_gold.jsonl",
        "reserve": "reserve_gold.jsonl",
        "firecrawl_live": "firecrawl_live_2026_gold.jsonl",
    }
    if args.data_dir is None:
        from huggingface_hub import hf_hub_download
        gold_by_split = {
            sp: load_jsonl(Path(hf_hub_download(repo_id=args.bench_repo, filename=split_files[sp], repo_type="dataset")))
            for sp in args.splits
        }
    else:
        gold_by_split = {sp: load_jsonl(args.data_dir / split_files[sp]) for sp in args.splits}

    prompts = []
    for sp in args.splits:
        prows = build_prompt_rows(gold_by_split[sp], max_new_tokens=2048)
        for r in prows:
            r["split"] = sp
        prompts.extend(prows)

    all_summaries = {}
    for m in args.models:
        summ = run_model_on_prompts(
            api_key, m, prompts, args.out_dir,
            concurrency=args.concurrency, rpm=args.rpm, temperature=args.temperature, budget_cap_usd=args.budget_per_model,
        )
        preds = load_jsonl(args.out_dir / f"{summ['slug']}_predictions.jsonl")
        scores = {}
        for sp, gitems in gold_by_split.items():
            rep, _ = score_prediction_list(gitems, preds)
            ov = rep["overall_pooled"]
            rp = rep["representative_slice"] or {}
            hd = rep["hard_slice"] or {}
            scores[sp] = {
                "n": len(gitems),
                "raw_json_valid_pct": ov["raw_json_valid_pct"],
                "grounded_exact_pct": ov["grounded_exact_pct"],
                "semantic_exact_pct": ov["semantic_exact_pct"],
                "target_exact_pct": ov["target_exact_pct"],
                "grounded_f1": ov["grounded_prf"]["f1"],
                "rep_em": rp.get("grounded_exact_pct", 0.0),
                "hard_em": hd.get("grounded_exact_pct", 0.0),
                "false_self_links": ov["false_self_links"],
            }
        all_gold = [it for sp in args.splits for it in gold_by_split[sp]]
        cov = score_prediction_list(all_gold, preds)[0]["overall_pooled"]
        scores["combined"] = {
            "n": len(all_gold),
            "raw_json_valid_pct": cov["raw_json_valid_pct"],
            "grounded_exact_pct": cov["grounded_exact_pct"],
            "semantic_exact_pct": cov["semantic_exact_pct"],
            "target_exact_pct": cov["target_exact_pct"],
            "grounded_f1": cov["grounded_prf"]["f1"],
            "false_self_links": cov["false_self_links"],
        }
        summ["scores"] = scores
        all_summaries[m] = summ

    (args.out_dir / "openrouter_frontier_summary.json").write_text(
        json.dumps(all_summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
