"""Complete deterministic evaluation & reporting harness for PasalCrossRef.

Scores:
- Deterministic baselines (prod_extract_citations, prod_web_crossref, upgraded_regex)
- Any model predictions JSONL (single-seed or multi-seed)
- Hybrid router (deterministic fast-path + model fallback)
- General capability controls (100 prompts across tools, knowledge, instructions, math)

Reports:
- Per-seed metrics + 3-seed mean/std
- Representative vs Hard slice metrics + per-stratum breakdown
- Firecrawl live-verified regulation subset metrics (when manifest supplied)
- Paired 95% law-family bootstrap CIs (10,000 draws) against untouched base & baselines
- Raw JSON validity vs fence-stripped semantic EM vs grounded EM (headline)
- Micro P/R/F1, evidence pass rate, negative exact accuracy, false self-links
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from baselines import run_prod_extract_citations, run_prod_web_crossref, run_upgraded_regex
from schema import SYSTEM_PROMPT, format_user_prompt
from scorer import aggregate_scores, paired_family_bootstrap_ci, score_item

# Import general control scorer
sys.path.insert(0, str(Path(__file__).resolve().parent / "controls"))
from score_controls import score_controls  # noqa: E402


# Deterministic complexity detector for Hybrid Pasal.id Router (tuned ONLY on dev!)
_EXT_HINT_RE = re.compile(
    r"\b(?:undang[- ]undang|uu\b|perppu|perpu|peraturan\s+pemerintah|\bpp\b|"
    r"peraturan\s+presiden|perpres|peraturan\s+menteri|permen|pmk\b|"
    r"peraturan\s+daerah|perda|peraturan\s+gubernur|pergub|peraturan\s+bupati|perbup|"
    r"peraturan\s+wali\s*kota|perwali|perwal|qanun|keputusan\s+presiden|keppres|"
    r"instruksi\s+presiden|inpres|keputusan\s+menteri|kepmen|peraturan\s+badan|perban|"
    r"peraturan\s+mahkamah|perma|pojk|pbi\b|pkpu|ketetapan\s+mpr|tap\s+mpr|"
    r"uud\b|1945|dicabut|dinyatakan\s+tidak\s+berlaku|diubah|disisipkan|dihapus|"
    r"tetap\s+berlaku|sebagaimana\s+dimaksud|pasal\s+\d|ayat\s+\(\d)",
    re.I,
)


def is_trivial_zero_citation(item: dict[str, Any]) -> bool:
    """High-precision deterministic filter for clauses with zero legal citation markers.

    Only routes to fast empty `{"references": []}` when NO external instrument name,
    NO operative legal verb, and NO Pasal/ayat reference marker appears in the body
    (excluding an opening `Pasal N` header).
    """
    if item.get("section") in ("mengingat", "pasal_perubahan", "ketentuan_penutup"):
        return False
    txt = item["text"]
    # Strip optional leading "Pasal 12 " header before checking
    body = re.sub(r"^\s*Pasal\s+\d+[A-Za-z]?\s*", "", txt, flags=re.I)
    return _EXT_HINT_RE.search(body) is None


def build_prompt_rows(
    gold_items: list[dict[str, Any]],
    *,
    fewshot_examples: list[dict[str, Any]] | None = None,
    max_new_tokens: int = 1024,
) -> list[dict[str, Any]]:
    rows = []
    fs_msgs: list[dict[str, str]] = []
    if fewshot_examples:
        for ex in fewshot_examples:
            fs_msgs.append({"role": "user", "content": format_user_prompt(ex)})
            fs_msgs.append({"role": "assistant", "content": json.dumps({"references": ex["references"]}, ensure_ascii=False)})
    for it in gold_items:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + fs_msgs + [
            {"role": "user", "content": format_user_prompt(it)}
        ]
        rows.append({
            "id": it["id"],
            "kind": "legal",
            "max_new_tokens": max_new_tokens,
            "messages": msgs,
        })
    return rows


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def score_prediction_list(
    gold_items: list[dict[str, Any]],
    preds_rows: list[dict[str, Any]],
    *,
    firecrawl_verified_works: set[int] | None = None,
    hybrid_fast_neg: bool = False,
) -> dict[str, Any]:
    gold_by_id = {it["id"]: it for it in gold_items}
    by_seed: dict[int, dict[str, str]] = defaultdict(dict)
    for r in preds_rows:
        if r["id"] in gold_by_id:
            by_seed[int(r.get("seed", 0))][r["id"]] = r.get("raw_text") if "raw_text" in r else r.get("raw", "")
    seeds = sorted(by_seed)

    all_item_rows: list[dict[str, Any]] = []
    per_seed_summary: dict[str, Any] = {}
    router_bypassed = 0

    for seed in seeds:
        pmap = by_seed[seed]
        seed_rows = []
        for it in gold_items:
            if hybrid_fast_neg and is_trivial_zero_citation(it):
                raw = '{"references": []}'
                if seed == seeds[0]:
                    router_bypassed += 1
            else:
                raw = pmap.get(it["id"], "")
            sr = score_item(it, raw)
            sr["seed"] = seed
            sr["stratum"] = it.get("stratum", "unknown")
            sr["section"] = it.get("section", "unknown")
            sr["label_source"] = it.get("label_source", "unknown")
            sr["is_rep"] = (sr["stratum"] == "representative")
            sr["firecrawl_verified"] = (
                int(it["work"]["id"]) in firecrawl_verified_works
                if firecrawl_verified_works is not None
                else False
            )
            seed_rows.append(sr)
            all_item_rows.append(sr)
        per_seed_summary[str(seed)] = aggregate_scores(seed_rows)

    def _mean_std(vals: list[float]) -> dict[str, float]:
        return {
            "mean": round(statistics.mean(vals), 4),
            "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
        }

    overall = aggregate_scores(all_item_rows)
    rep_rows = [r for r in all_item_rows if r["is_rep"]]
    hard_rows = [r for r in all_item_rows if not r["is_rep"]]
    by_stratum: dict[str, Any] = {}
    for st in sorted({r["stratum"] for r in all_item_rows}):
        by_stratum[st] = aggregate_scores([r for r in all_item_rows if r["stratum"] == st])
    by_section: dict[str, Any] = {}
    for sec in sorted({r["section"] for r in all_item_rows}):
        by_section[sec] = aggregate_scores([r for r in all_item_rows if r["section"] == sec])
    by_label_source: dict[str, Any] = {}
    for ls in sorted({r["label_source"] for r in all_item_rows}):
        by_label_source[ls] = aggregate_scores([r for r in all_item_rows if r["label_source"] == ls])

    out: dict[str, Any] = {
        "seeds": seeds,
        "overall_pooled": overall,
        "seed_grounded_exact_pct": _mean_std([per_seed_summary[str(s)]["grounded_exact_pct"] for s in seeds]),
        "seed_semantic_exact_pct": _mean_std([per_seed_summary[str(s)]["semantic_exact_pct"] for s in seeds]),
        "seed_grounded_f1": _mean_std([per_seed_summary[str(s)]["grounded_prf"]["f1"] for s in seeds]),
        "representative_slice": aggregate_scores(rep_rows) if rep_rows else None,
        "hard_slice": aggregate_scores(hard_rows) if hard_rows else None,
        "by_stratum": by_stratum,
        "by_section": by_section,
        "by_label_source": by_label_source,
        "per_seed": per_seed_summary,
    }
    if firecrawl_verified_works is not None:
        fc_rows = [r for r in all_item_rows if r["firecrawl_verified"]]
        out["firecrawl_verified_slice"] = aggregate_scores(fc_rows) if fc_rows else None
    if hybrid_fast_neg:
        out["hybrid_router"] = {
            "bypassed_items": router_bypassed,
            "total_items": len(gold_items),
            "bypass_pct": round(100.0 * router_bypassed / len(gold_items), 2) if gold_items else 0.0,
        }
    return out, all_item_rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", type=Path, required=True, help="Gold split JSONL")
    p.add_argument("--preds", action="append", default=[], help="Named predictions as label=path/to/predictions.jsonl")
    p.add_argument("--base-label", default=None, help="Label to use as paired bootstrap baseline (default: first --preds)")
    p.add_argument("--controls-answers", type=Path, default=None)
    p.add_argument("--firecrawl-json", type=Path, default=None)
    p.add_argument("--include-baselines", action="store_true")
    p.add_argument("--hybrid-for", default=None, help="Also evaluate hybrid fast-path router for this label")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    gold_items = load_jsonl(args.gold)
    fc_works: set[int] | None = None
    if args.firecrawl_json and args.firecrawl_json.exists():
        fc_data = json.loads(args.firecrawl_json.read_text(encoding="utf-8"))
        recs = fc_data.get("records") or fc_data.get("results") or []
        fc_works = {
            int(r["work_id"]) for r in recs
            if (r.get("verified") or r.get("bpk_search_verified") or r.get("status") == "verified")
            and r.get("work_id") is not None
        }

    systems_report: dict[str, Any] = {}
    systems_rows: dict[str, list[dict[str, Any]]] = {}

    if args.include_baselines:
        for bname, bfn in (
            ("prod_extract_citations", run_prod_extract_citations),
            ("prod_web_crossref", run_prod_web_crossref),
            ("upgraded_regex", run_upgraded_regex),
        ):
            b_preds = [{"id": it["id"], "seed": 0, "raw_text": bfn(it)} for it in gold_items]
            rep, rows = score_prediction_list(gold_items, b_preds, firecrawl_verified_works=fc_works)
            systems_report[bname] = rep
            systems_rows[bname] = rows

    for spec in args.preds:
        label, path_str = spec.split("=", 1)
        preds = load_jsonl(Path(path_str))
        rep, rows = score_prediction_list(gold_items, preds, firecrawl_verified_works=fc_works)
        if args.controls_answers and args.controls_answers.exists():
            ctrl_preds = [r for r in preds if r.get("kind") == "general_control"]
            if ctrl_preds:
                rep["general_controls"] = score_controls(args.controls_answers, ctrl_preds)
        systems_report[label] = rep
        systems_rows[label] = rows

        if args.hybrid_for and label == args.hybrid_for:
            h_rep, h_rows = score_prediction_list(gold_items, preds, firecrawl_verified_works=fc_works, hybrid_fast_neg=True)
            systems_report[f"{label}_hybrid"] = h_rep
            systems_rows[f"{label}_hybrid"] = h_rows

    # Paired law-family bootstrap CIs vs base-label and vs upgraded_regex
    paired_cis: dict[str, Any] = {}
    anchors = []
    if args.base_label and args.base_label in systems_rows:
        anchors.append(args.base_label)
    elif args.preds:
        anchors.append(args.preds[0].split("=", 1)[0])
    if "upgraded_regex" in systems_rows and "upgraded_regex" not in anchors:
        anchors.append("upgraded_regex")

    for anchor in anchors:
        for label, rows in systems_rows.items():
            if label == anchor:
                continue
            key = f"{label}_vs_{anchor}"
            paired_cis[key] = {
                "overall_grounded_exact": paired_family_bootstrap_ci(systems_rows[anchor], rows, metric_key="grounded_exact"),
                "overall_semantic_exact": paired_family_bootstrap_ci(systems_rows[anchor], rows, metric_key="semantic_exact"),
            }
            rep_a = [r for r in systems_rows[anchor] if r["is_rep"]]
            rep_c = [r for r in rows if r["is_rep"]]
            hard_a = [r for r in systems_rows[anchor] if not r["is_rep"]]
            hard_c = [r for r in rows if not r["is_rep"]]
            if rep_a and rep_c:
                paired_cis[key]["rep_grounded_exact"] = paired_family_bootstrap_ci(rep_a, rep_c, metric_key="grounded_exact")
            if hard_a and hard_c:
                paired_cis[key]["hard_grounded_exact"] = paired_family_bootstrap_ci(hard_a, hard_c, metric_key="grounded_exact")

    report = {
        "gold_path": str(args.gold),
        "n_gold_items": len(gold_items),
        "n_gold_families": len({it["family_id"] for it in gold_items}),
        "firecrawl_verified_works_count": len(fc_works) if fc_works is not None else 0,
        "systems": systems_report,
        "paired_family_bootstrap_ci95": paired_cis,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    # Compact console summary table
    print(f"\n=== Eval Summary: {args.gold.name} (n={len(gold_items)}, families={report['n_gold_families']}) ===")
    print(f"{'System':<28} {'RawJSON':>7} {'GrndEM':>7} {'SemEM':>7} {'TgtEM':>7} {'GrndF1':>7} {'RepEM':>7} {'HardEM':>7} {'F-Self':>6}")
    for name, rep in systems_report.items():
        ov = rep["overall_pooled"]
        rp = rep["representative_slice"]
        hd = rep["hard_slice"]
        print(
            f"{name:<28} "
            f"{ov['raw_json_valid_pct']:>6.1f}% "
            f"{ov['grounded_exact_pct']:>6.1f}% "
            f"{ov['semantic_exact_pct']:>6.1f}% "
            f"{ov.get('target_exact_pct', 0):>6.1f}% "
            f"{ov['grounded_prf']['f1']:>6.1f}% "
            f"{(rp['grounded_exact_pct'] if rp else 0):>6.1f}% "
            f"{(hd['grounded_exact_pct'] if hd else 0):>6.1f}% "
            f"{ov['false_self_links']:>6d}"
        )


if __name__ == "__main__":
    main()
