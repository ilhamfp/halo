"""Reproducible OpenRouter-Routed Residual Error & Disagreement Auditor.

Takes every 2026 article where our fine-tuned `Pasal-CrossRef-Ministral-3-14B` misses
gold Grounded EM (seed 42) and routes a structured diagnostic packet to a frontier
auditor model via OpenRouter (e.g. `anthropic/claude-sonnet-4.6`), logging per-request
OpenRouter receipts (`openrouter_id`, `provider`, `in_tok`, `out_tok`, `cost_usd`).

Classifies each residual miss into an auditable failure taxonomy:
- `quote_boundary_only`: semantically exact extraction whose verbatim evidence quote
  shortened or split a contiguous span.
- `model_recall_miss`: model missed a valid explicit statutory citation present in text.
- `model_precision_extra`: model extracted an extra or non-explicit citation.
- `model_relation_or_scope_error`: right regulation, wrong relation (`mengubah`/`mencabut`/`merujuk`) or scope.
- `model_issuer_or_field_error`: right regulation, wrong `issuer_region`, `instrument_type`, or provision coordinate.
- `ambiguous_statutory_edge_case`: genuinely ambiguous Indonesian drafting / multi-clause repeal or gold-edge nuance.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import load_jsonl  # noqa: E402
from openrouter_bench import call_openrouter  # noqa: E402
from scorer import score_item  # noqa: E402

AUDIT_SYSTEM = """You are an independent legal-NLP failure auditor for Indonesian statutory cross-reference extraction (PasalCrossRef).
Given an article's metadata, verbatim Indonesian text, the deterministic gold references, the fine-tuned Ministral-3-14B prediction, and the deterministic scorer breakdown, classify the ROOT CAUSE of the exact-match miss into EXACTLY ONE category:
- "quote_boundary_only" (semantic_exact=true, only verbatim evidence substring formatting differed)
- "model_recall_miss" (model missed one or more explicit statutory citations present in text)
- "model_precision_extra" (model emitted an extra/unsupported citation or false self-link)
- "model_relation_or_scope_error" (right target regulation, wrong relation or scope)
- "model_issuer_or_field_error" (right target regulation, wrong issuer_region, instrument_type, number, or pasal/ayat/huruf/angka)
- "ambiguous_statutory_edge_case" (genuinely ambiguous Indonesian statutory drafting or debatable edge case)

Respond ONLY with strict JSON:
{"category": "...", "severity": "minor" | "moderate" | "major", "summary_en": "1-2 concise plain-English sentences explaining what went wrong."}"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--preds", type=Path, required=True)
    p.add_argument("--auditor-model", default="anthropic/claude-sonnet-4.6")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=6)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    assert api_key, "OPENROUTER_API_KEY required"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    gold = load_jsonl(args.gold)
    preds = load_jsonl(args.preds)
    pred_by_id = {r["id"]: r for r in preds if int(r.get("seed", args.seed)) == args.seed and r.get("kind", "legal") == "legal"}

    misses = []
    for g in gold:
        raw = (pred_by_id.get(g["id"]) or {}).get("raw_text", "")
        sc = score_item(g, raw)
        if not sc["grounded_exact"]:
            misses.append((g, raw, sc))

    print(f"[OpenRouter Audit] Auditing {len(misses)}/{len(gold)} seed-{args.seed} misses using {args.auditor_model}", flush=True)

    def _audit_one(item_tuple: tuple[dict[str, Any], str, dict[str, Any]]) -> dict[str, Any]:
        g, raw, sc = item_tuple
        w = g["work"]
        user_msg = json.dumps(
            {
                "id": g["id"],
                "stratum": g.get("stratum"),
                "source_work": f"{w.get('type_code')} No {w.get('number')}/{w.get('year')} ({w.get('issuer_region') or 'Nasional'})",
                "section": g.get("section"),
                "current_pasal": g.get("current_pasal"),
                "text": g["text"][:3500],
                "gold_references": g.get("references", []),
                "model_raw_output": raw[:3500],
                "scorer_flags": {
                    "raw_json_valid": sc["raw_json_valid"],
                    "semantic_exact": sc["semantic_exact"],
                    "target_exact": sc["target_exact"],
                    "norel_noiss_exact": sc["norel_noiss_exact"],
                    "false_self_links": sc["false_self_links"],
                    "ev_errors": sc.get("ev_errors", []),
                },
            },
            ensure_ascii=False,
        )
        msgs = [{"role": "system", "content": AUDIT_SYSTEM}, {"role": "user", "content": user_msg}]
        time.sleep(3.6)  # Respect OpenRouter new-account 20 RPM limit cleanly
        res = call_openrouter(api_key, args.auditor_model, msgs, temperature=0.0, max_tokens=512, max_retries=8)
        parsed = {"category": "parse_error", "severity": "moderate", "summary_en": res.get("raw_text", "")[:240]}
        txt = (res.get("raw_text") or "").strip()
        try:
            s = txt[txt.find("{") : txt.rfind("}") + 1]
            obj = json.loads(s)
            if isinstance(obj, dict) and obj.get("category"):
                parsed = obj
        except Exception:
            pass
        return {
            "id": g["id"],
            "stratum": g.get("stratum"),
            "semantic_exact": sc["semantic_exact"],
            "target_exact": sc["target_exact"],
            "category": parsed.get("category", "unknown"),
            "severity": parsed.get("severity", "moderate"),
            "summary_en": parsed.get("summary_en", ""),
            "openrouter_id": res["openrouter_id"],
            "provider": res["provider"],
            "in_tok": res["in_tok"],
            "out_tok": res["out_tok"],
            "cost_usd": res["cost_usd"],
            "latency_ms": res["latency_ms"],
            "prompt_sha256": hashlib.sha256(json.dumps(msgs, ensure_ascii=False).encode("utf-8")).hexdigest(),
        }

    records = []
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        for rec in ex.map(_audit_one, misses):
            records.append(rec)

    cats = Counter(r["category"] for r in records)
    sevs = Counter(r["severity"] for r in records)
    total_cost = sum(float(r.get("cost_usd") or 0.0) for r in records)
    summary = {
        "auditor_model": args.auditor_model,
        "seed": args.seed,
        "total_gold": len(gold),
        "total_misses_audited": len(records),
        "total_cost_usd": round(total_cost, 6),
        "elapsed_seconds": round(time.time() - t0, 2),
        "by_category": dict(cats),
        "by_severity": dict(sevs),
        "records": records,
    }
    out_f = args.out_dir / "openrouter_residual_error_audit.json"
    out_f.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Audited {len(records)} misses in {summary['elapsed_seconds']}s (${total_cost:.4f}): {dict(cats)}", flush=True)


if __name__ == "__main__":
    main()
