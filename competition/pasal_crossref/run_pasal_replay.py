"""Run offline Pasal.id WorkIndex.resolve() production replay across systems on a gold split.

Loads Pasal.id's unchanged `WorkIndex` from `scripts/ops/work_card/resolve.py` against
a local frozen slim `works` catalog snapshot (read-only, zero DB writes).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from baselines import run_prod_extract_citations, run_prod_web_crossref, run_upgraded_regex
from eval_harness import is_trivial_zero_citation, load_jsonl
from pasal_replay import replay_predictions


def load_work_index(pasal_repo: Path, catalog_jsonl: Path) -> Any:
    sys.path.insert(0, str(pasal_repo / "scripts"))
    sys.path.insert(0, str(pasal_repo / "scripts" / "ops" / "work_card"))
    from resolve import WorkIndex  # type: ignore

    rows = []
    with catalog_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return WorkIndex(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--pasal-repo", type=Path, required=True)
    p.add_argument("--catalog-jsonl", type=Path, required=True)
    p.add_argument("--preds", action="append", default=[], help="label=path/to/predictions.jsonl[:gen_seconds_per_seed]")
    p.add_argument("--hybrid-for", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-usd-per-hour", type=float, default=4.50)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    gold = load_jsonl(args.gold)
    wi = load_work_index(args.pasal_repo, args.catalog_jsonl)
    print(f"Loaded Pasal.id WorkIndex with {len(wi.by_id):,} works", flush=True)

    results: dict[str, Any] = {}
    for bname, bfn, leg_no_rel in (
        ("prod_extract_citations", run_prod_extract_citations, True),
        ("prod_web_crossref", run_prod_web_crossref, True),
        ("upgraded_regex_v3", run_upgraded_regex, False),
    ):
        pmap = {it["id"]: bfn(it) for it in gold}
        results[bname] = replay_predictions(
            gold, pmap, work_index=wi, seconds_total=0.2, gpu_usd_per_hour=0.0, legacy_no_relation=leg_no_rel,
        )

    for spec in args.preds:
        label, rest = spec.split("=", 1)
        if ":" in rest:
            p_str, sec_str = rest.rsplit(":", 1)
            sec_total = float(sec_str)
        else:
            p_str = rest
            # Auto-read runtime.json if next to predictions.jsonl
            rt_p = Path(p_str).parent / "runtime.json"
            if rt_p.exists():
                rt = json.loads(rt_p.read_text())
                n_seeds = max(1, len(rt.get("seeds") or [1]))
                n_prompts = max(1, int(rt.get("n_prompts") or len(gold)))
                sec_total = (float(rt.get("gen_seconds", 0.0)) / n_seeds) * (len(gold) / n_prompts)
            else:
                sec_total = None

        rows = load_jsonl(Path(p_str))
        pmap = {r["id"]: r.get("raw_text", r.get("raw", "")) for r in rows if int(r.get("seed", args.seed)) == args.seed and r.get("kind", "legal") == "legal"}
        results[label] = replay_predictions(gold, pmap, work_index=wi, seconds_total=sec_total, gpu_usd_per_hour=args.gpu_usd_per_hour)

        if args.hybrid_for and label == args.hybrid_for:
            h_pmap = {}
            bypassed = 0
            for it in gold:
                if is_trivial_zero_citation(it):
                    h_pmap[it["id"]] = '{"references": []}'
                    bypassed += 1
                else:
                    h_pmap[it["id"]] = pmap.get(it["id"], "")
            h_sec = sec_total * (1.0 - bypassed / len(gold)) if sec_total else None
            results[f"{label}_hybrid"] = replay_predictions(gold, h_pmap, work_index=wi, seconds_total=h_sec, gpu_usd_per_hour=args.gpu_usd_per_hour)
            results[f"{label}_hybrid"]["router_bypassed_pct"] = round(100.0 * bypassed / len(gold), 2)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")

    print(f"\n=== Offline Pasal.id Replay per 1,000 legislative units ({args.gold.name}, seed={args.seed}) ===")
    print(f"{'System':<24} {'TgtVal/1k':>9} {'CatTgt/1k':>9} {'FullVal/1k':>10} {'Op/1k':>7} {'CatEx/1k':>9} {'Unsafe/1k':>9} {'FSelf/1k':>8} {'$/1k':>8}")
    for name, r in results.items():
        p1k = r["per_1k"]
        cost = r["serving_cost"].get("usd_per_1k_articles", 0.0)
        print(
            f"{name:<24} "
            f"{p1k.get('target_valid_links_per_1k', 0):>9.1f} "
            f"{p1k.get('catalog_resolved_target_valid_per_1k', 0):>9.1f} "
            f"{p1k.get('valid_grounded_links_per_1k', 0):>10.1f} "
            f"{p1k.get('valid_operative_links_per_1k', 0):>7.1f} "
            f"{p1k.get('catalog_resolved_exact_per_1k', 0):>9.1f} "
            f"{p1k.get('unsafe_wrong_links_per_1k', 0):>9.1f} "
            f"{p1k.get('false_self_links_per_1k', 0):>8.1f} "
            f"${cost:>7.4f}"
        )


if __name__ == "__main__":
    main()
