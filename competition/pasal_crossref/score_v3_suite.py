"""Comprehensive V3 evaluation & statistical reporting utility for PasalCrossRef V3."""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR / "controls"))

from baselines import run_prod_extract_citations, run_prod_web_crossref, run_upgraded_regex  # noqa: E402
from eval_harness import load_jsonl, score_prediction_list  # noqa: E402
from score_controls import score_controls  # noqa: E402
from scorer import score_item  # noqa: E402


def family_key(item: dict[str, Any]) -> str:
    fc = item.get("family_id") or item.get("family_cluster")
    if fc:
        return str(fc)
    wk = item.get("work") or {}
    wid = item.get("work_id") if item.get("work_id") is not None else wk.get("id")
    if wid is not None:
        return f"work:{wid}"
    return str(item.get("doc_slug") or item["id"])


def paired_family_bootstrap(
    gold_items: list[dict[str, Any]],
    preds_a: list[dict[str, Any]],
    preds_b: list[dict[str, Any]],
    metric: str = "grounded_exact",
    n_boot: int = 5000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired bootstrap CI over law-family clusters comparing arm A (ours) vs arm B (baseline).

    For multi-seed predictions, each item's score is averaged across seeds first so every
    law family carries equal per-item weight regardless of seed count.
    """
    gold_by_id = {g["id"]: g for g in gold_items}

    def per_item_means(preds: list[dict[str, Any]]) -> dict[str, float]:
        by_id: dict[str, list[float]] = defaultdict(list)
        for p in preds:
            gid = p["id"]
            if gid not in gold_by_id:
                continue
            sc = score_item(gold_by_id[gid], p.get("raw_text", p.get("raw", "")))
            if metric == "grounded_exact":
                val = 1.0 if sc["grounded_exact"] else 0.0
            elif metric == "semantic_exact":
                val = 1.0 if sc["semantic_exact"] else 0.0
            elif metric == "target_exact":
                val = 1.0 if sc["target_exact"] else 0.0
            elif metric == "norel_noiss_exact":
                val = 1.0 if sc["norel_noiss_exact"] else 0.0
            else:
                raise ValueError(f"Unknown metric: {metric}")
            by_id[gid].append(val)
        return {gid: (sum(vs) / len(vs) if vs else 0.0) for gid, vs in by_id.items()}

    ma = per_item_means(preds_a)
    mb = per_item_means(preds_b)

    fams: dict[str, list[tuple[float, float]]] = defaultdict(list)
    wins = ties = losses = 0
    for g in gold_items:
        gid = g["id"]
        va = ma.get(gid, 0.0)
        vb = mb.get(gid, 0.0)
        fams[family_key(g)].append((va, vb))
        if va > vb + 1e-9:
            wins += 1
        elif vb > va + 1e-9:
            losses += 1
        else:
            ties += 1

    fam_list = list(fams.values())
    n_fams = len(fam_list)
    mean_a = 100.0 * sum(va for grp in fam_list for va, _ in grp) / len(gold_items)
    mean_b = 100.0 * sum(vb for grp in fam_list for _, vb in grp) / len(gold_items)
    delta = mean_a - mean_b

    rng = random.Random(seed)
    deltas = []
    for _ in range(n_boot):
        sa = sb = n = 0.0
        for _ in range(n_fams):
            grp = fam_list[rng.randrange(n_fams)]
            for va, vb in grp:
                sa += va
                sb += vb
                n += 1.0
        deltas.append(100.0 * (sa - sb) / n)
    deltas.sort()
    lo = deltas[int(0.025 * n_boot)]
    hi = deltas[int(0.975 * n_boot)]
    p_nonpos = sum(1 for d in deltas if d <= 0.0) / n_boot
    return {
        "metric": metric,
        "n_items": len(gold_items),
        "n_families": n_fams,
        "arm_a_pct": round(mean_a, 2),
        "arm_b_pct": round(mean_b, 2),
        "delta_pp": round(delta, 2),
        "ci95_low_pp": round(lo, 2),
        "ci95_high_pp": round(hi, 2),
        "p_boot_one_sided": round(p_nonpos, 5),
        "item_wins": wins,
        "item_ties": ties,
        "item_losses": losses,
    }


def diagnose_errors(gold_items: list[dict[str, Any]], preds: list[dict[str, Any]], seed: int = 42) -> dict[str, Any]:
    """Return structured error taxonomy on a single seed (default 42)."""
    pred_by_id = {p["id"]: p for p in preds if int(p.get("seed", seed)) == seed}
    if not pred_by_id:
        pred_by_id = {p["id"]: p for p in preds}
    cats: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    dup_cabut_tidber = 0
    for g in gold_items:
        p = pred_by_id.get(g["id"])
        raw = p.get("raw_text", p.get("raw", "")) if p else ""
        sc = score_item(g, raw)
        if sc["grounded_exact"]:
            continue
        if not sc["raw_json_valid"]:
            cat = "invalid_json"
        elif sc["semantic_exact"] and not sc["grounded_exact"]:
            cat = "evidence_quote_only"
        elif sc["target_exact"] and not sc["semantic_exact"]:
            cat = "relation_only"
        elif sc["norel_noiss_exact"] and not sc["target_exact"]:
            cat = "issuer_only"
        elif sc["false_self_links"] > 0:
            cat = "false_self_link"
        else:
            cat = "missed_or_extra_target"
        cats[cat] += 1
        # Check if model predicted both mencabut & menyatakan_tidak_berlaku on same target
        try:
            parsed_obj = json.loads(raw.strip())
            pred_refs = (parsed_obj.get("references", []) if isinstance(parsed_obj, dict) else []) or []
        except Exception:
            pred_refs = []
        rels_by_tgt: dict[tuple, set[str]] = defaultdict(set)
        for r in pred_refs:
            k = (r.get("kind"), r.get("type"), r.get("number"), r.get("year"), r.get("pasal"), r.get("ayat"))
            rels_by_tgt[k].add(r.get("relation", ""))
        if any({"mencabut", "menyatakan_tidak_berlaku"}.issubset(v) for v in rels_by_tgt.values()):
            dup_cabut_tidber += 1
        examples.append({
            "id": g["id"],
            "category": cat,
            "stratum": g.get("stratum"),
            "label_source": g.get("label_source"),
            "doc_type": g.get("doc_type"),
            "n_gold": len(g.get("references", [])),
            "n_pred": len(pred_refs),
            "ev_errors": sc.get("ev_errors", []),
            "gold": g.get("references", []),
            "pred": pred_refs,
        })
    return {
        "seed": seed,
        "total_items": len(gold_items),
        "total_misses": len(examples),
        "by_category": dict(cats),
        "dup_mencabut_and_tidber_count": dup_cabut_tidber,
        "examples": examples,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--preds", action="append", required=True, help="name=/path/to/predictions.jsonl")
    p.add_argument("--controls-answers", type=Path, default=None)
    p.add_argument("--firecrawl-json", type=Path, default=None)
    p.add_argument("--diagnose-arm", default=None)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    gold = load_jsonl(args.gold)
    fc_works = None
    if args.firecrawl_json and args.firecrawl_json.exists():
        fc_data = json.loads(args.firecrawl_json.read_text())
        fc_works = {int(r["work_id"]) for r in fc_data.get("records", []) if r.get("verified")}

    results: dict[str, Any] = {"gold": str(args.gold), "n_gold": len(gold), "arms": {}}
    loaded_preds: dict[str, list[dict[str, Any]]] = {}

    for spec in args.preds:
        name, path_s = spec.split("=", 1)
        preds = load_jsonl(Path(path_s))
        loaded_preds[name] = preds
        rep, _ = score_prediction_list(gold, preds, firecrawl_verified_works=fc_works)
        hrep, _ = score_prediction_list(gold, preds, firecrawl_verified_works=fc_works, hybrid_fast_neg=True)
        entry: dict[str, Any] = {"standalone": rep, "hybrid": hrep}
        if args.controls_answers and args.controls_answers.exists():
            cpreds = [r for r in preds if r.get("kind") == "general_control"]
            if cpreds:
                entry["controls"] = score_controls(args.controls_answers, cpreds)
        results["arms"][name] = entry
        ov = rep["overall_pooled"]
        rp = rep["representative_slice"] or {}
        hd = rep["hard_slice"] or {}
        op = rep.get("by_slice", {}).get("operative_any", {})
        print(
            f"{name:22s} | RawJSON={ov['raw_json_valid_pct']:5.1f}% | "
            f"GrndEM={ov['grounded_exact_pct']:5.2f}% | SemEM={ov['semantic_exact_pct']:5.2f}% | "
            f"TgtEM={ov['target_exact_pct']:5.2f}% | GrndF1={ov['grounded_prf']['f1']:5.2f}% | "
            f"RepEM={rp.get('grounded_exact_pct', 0):5.2f}% | HardEM={hd.get('grounded_exact_pct', 0):5.2f}% | "
            f"OpEM={op.get('grounded_exact_pct', 0):5.2f}% | FSelf={ov['false_self_links']:3d}"
        )
        if "controls" in entry:
            cs = entry["controls"]
            parts = []
            for k in sorted(cs):
                if k == "overall":
                    continue
                v = cs[k]
                if "math" in k:
                    parts.append(f"{k}=strict:{v['strict_pct']:.1f}%/ext:{v['extracted_pct']:.1f}%")
                else:
                    parts.append(f"{k}={v['strict_pct']:.1f}%")
            print(f"   CONTROLS: {' | '.join(parts)}")

    if args.diagnose_arm and args.diagnose_arm in loaded_preds:
        diag = diagnose_errors(gold, loaded_preds[args.diagnose_arm])
        results["diagnosis"] = diag
        print(f"\n=== Error Diagnosis for {args.diagnose_arm} (seed {diag['seed']}) ===")
        print("Total misses:", diag["total_misses"], "dup_cabut_tidber:", diag["dup_mencabut_and_tidber_count"])
        print("By category:", json.dumps(diag["by_category"], indent=2))

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
