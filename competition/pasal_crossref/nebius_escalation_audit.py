"""Nebius Token Factory cross-model verification & dev-calibrated selective escalation audit.

Measures two real production uses of Nebius Token Factory alongside our local post-trained
Pasal-CrossRef-Nemotron-3.5-Lightning model (strictly separate from the standalone ft-nemotron metric!):
1. Automated Disagreement Audit: flags local predictions that disagree with a Nebius Token Factory
   verifier (`nvidia/Nemotron-3.5-Super-VL` or `deepseek-ai/DeepSeek-V4.1-Flash-1017`), measuring
   error-capture recall and high-confidence agreement accuracy for Pasal.id editorial workflows.
2. Dev-Calibrated Selective Escalation: evaluates deterministic risk triggers (e.g., `pasal_perubahan`
   amending articles or deterministic evidence-gate failures) calibrated ONLY on `dev_gold` (2025)
   before measuring frozen 2026 `test_gold` / `reserve_gold` / `firecrawl_live` impact & cost.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import load_jsonl, score_prediction_list  # noqa: E402
from schema import strip_json_fences  # noqa: E402
from scorer import canonical_tuple, check_evidence, score_item  # noqa: E402


def pred_canonical_set(item: dict[str, Any], raw: str) -> tuple[set[tuple[Any, ...]], bool, bool]:
    """Return (grounded_canonical_set, json_ok, all_ev_ok)."""
    parsed, _, _ = strip_json_fences(raw)
    if parsed is None:
        return set(), False, False
    refs = parsed.get("references") or []
    out: set[tuple[Any, ...]] = set()
    all_ok = True
    for r in refs:
        if not isinstance(r, dict):
            all_ok = False
            continue
        reasons = check_evidence(r, item["text"], current_pasal=item.get("current_pasal"), section=item.get("section"))
        if reasons:
            all_ok = False
        else:
            out.add(canonical_tuple(r))
    return out, True, all_ok


def should_escalate(item: dict[str, Any], local_raw: str, policy: str) -> bool:
    _, json_ok, ev_ok = pred_canonical_set(item, local_raw)
    if policy == "gate_fail_only":
        return (not json_ok) or (not ev_ok)
    if policy == "pasal_perubahan_or_gate_fail":
        return (item.get("section") == "pasal_perubahan") or (not json_ok) or (not ev_ok)
    if policy == "hard_amending_or_gate_fail":
        return (item.get("section") == "pasal_perubahan") or ("perubahan" in (item.get("stratum") or "")) or (not json_ok) or (not ev_ok)
    raise ValueError(f"Unknown policy: {policy}")


def evaluate_split(
    gold: list[dict[str, Any]],
    local_map: dict[str, str],
    verifier_map: dict[str, str],
    policy: str,
) -> dict[str, Any]:
    local_preds = [{"id": g["id"], "seed": 42, "raw_text": local_map.get(g["id"], "")} for g in gold]
    ver_preds = [{"id": g["id"], "seed": 42, "raw_text": verifier_map.get(g["id"], "")} for g in gold]

    # 1. Selective escalation predictions
    esc_preds = []
    n_escalated = 0
    esc_wins = esc_losses = esc_ties = 0
    # 2. Disagreement audit
    agree_correct = agree_total = 0
    disagree_errors_caught = disagree_total = local_total_errors = 0

    for g in gold:
        gid = g["id"]
        lraw = local_map.get(gid, "")
        vraw = verifier_map.get(gid, "")
        lsc = score_item(g, lraw)
        vsc = score_item(g, vraw)

        lset, _, _ = pred_canonical_set(g, lraw)
        vset, _, _ = pred_canonical_set(g, vraw)
        if not lsc["grounded_exact"]:
            local_total_errors += 1
        if lset == vset:
            agree_total += 1
            if lsc["grounded_exact"]:
                agree_correct += 1
        else:
            disagree_total += 1
            if not lsc["grounded_exact"]:
                disagree_errors_caught += 1

        if should_escalate(g, lraw, policy) and gid in verifier_map:
            n_escalated += 1
            chosen = vraw
            if vsc["grounded_exact"] and not lsc["grounded_exact"]:
                esc_wins += 1
            elif lsc["grounded_exact"] and not vsc["grounded_exact"]:
                esc_losses += 1
            else:
                esc_ties += 1
        else:
            chosen = lraw
        esc_preds.append({"id": gid, "seed": 42, "raw_text": chosen})

    rep_local, _ = score_prediction_list(gold, local_preds)
    rep_ver, _ = score_prediction_list(gold, ver_preds)
    rep_esc, _ = score_prediction_list(gold, esc_preds)

    return {
        "n_items": len(gold),
        "policy": policy,
        "local_only": rep_local["overall_pooled"],
        "nebius_verifier_only": rep_ver["overall_pooled"],
        "selective_escalation": rep_esc["overall_pooled"],
        "escalation_stats": {
            "n_escalated": n_escalated,
            "escalated_pct": round(100.0 * n_escalated / len(gold), 2),
            "local_retained_pct": round(100.0 * (len(gold) - n_escalated) / len(gold), 2),
            "wins": esc_wins,
            "losses": esc_losses,
            "ties": esc_ties,
            "delta_em_pp": round(
                rep_esc["overall_pooled"]["grounded_exact_pct"] - rep_local["overall_pooled"]["grounded_exact_pct"], 2
            ),
        },
        "disagreement_audit": {
            "agree_count": agree_total,
            "agree_pct": round(100.0 * agree_total / len(gold), 2),
            "agree_exact_match_pct": round(100.0 * agree_correct / agree_total, 2) if agree_total else 0.0,
            "disagree_count": disagree_total,
            "local_total_errors": local_total_errors,
            "errors_caught_by_disagreement": disagree_errors_caught,
            "error_capture_recall_pct": round(100.0 * disagree_errors_caught / local_total_errors, 2) if local_total_errors else 0.0,
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", action="append", required=True, help="split=/path/to/gold.jsonl")
    p.add_argument("--local-preds", type=Path, required=True)
    p.add_argument("--verifier-preds", type=Path, required=True)
    p.add_argument("--verifier-name", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--policy", default="pasal_perubahan_or_gate_fail", choices=["gate_fail_only", "pasal_perubahan_or_gate_fail", "hard_amending_or_gate_fail"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    local_rows = load_jsonl(args.local_preds)
    local_map = {
        r["id"]: r.get("raw_text", r.get("raw", ""))
        for r in local_rows
        if int(r.get("seed", args.seed)) == args.seed and r.get("kind", "legal") == "legal"
    }
    ver_rows = load_jsonl(args.verifier_preds)
    ver_map = {r["id"]: r.get("raw_text", r.get("raw", "")) for r in ver_rows if r.get("kind", "legal") == "legal"}

    out: dict[str, Any] = {"verifier": args.verifier_name, "policy": args.policy, "seed": args.seed, "splits": {}}
    for spec in args.gold:
        sp, gp = spec.split("=", 1)
        gold = load_jsonl(Path(gp))
        res = evaluate_split(gold, local_map, ver_map, args.policy)
        out["splits"][sp] = res
        l_em = res["local_only"]["grounded_exact_pct"]
        v_em = res["nebius_verifier_only"]["grounded_exact_pct"]
        e_em = res["selective_escalation"]["grounded_exact_pct"]
        es = res["escalation_stats"]
        da = res["disagreement_audit"]
        print(
            f"[{sp.upper()} | {args.verifier_name}] Local={l_em:.2f}% | Verifier={v_em:.2f}% | "
            f"Hybrid({es['escalated_pct']:.1f}% esc)={e_em:.2f}% ({es['delta_em_pp']:+.2f} pp, {es['wins']}W/{es['losses']}L) | "
            f"Agree={da['agree_pct']:.1f}% (acc={da['agree_exact_match_pct']:.2f}%) | ErrRecall={da['error_capture_recall_pct']:.1f}%"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
