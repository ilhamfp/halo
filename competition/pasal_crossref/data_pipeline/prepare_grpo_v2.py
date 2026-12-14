"""Reproducible Stage-3 Verifiable + White Circle Offline GRPO dataset builder for PasalCrossRef.

Pipeline overview (100% <=2024 training data, 0% 2025/2026 leakage, 0% adjudicator circularity):
1. Sample K=8 rollouts from merged Stage-2 checkpoint (`ilhamfp/Pasal-CrossRef-Qwen3-4B`) across
   hardest <=2024 legal units (`train_v3_legal.jsonl`) and clean preservation prompts
   (`preserve_train_v3.jsonl`) using vLLM (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1`).
2. Score every legal completion deterministically with `scorer.py`:
     r_det = (1.0 if grounded_exact else 0.0)
             + 0.5 * (grounded_f1 / 100.0)
             - 0.4 * n_quote_gate_errors
             - 0.8 * false_self_links
             - (0.2 if not raw_json_valid else 0.0)   # -1.0 if invalid JSON
3. Apply the Zero-Noise Verifiability Gate before policy scoring:
   - Keep pure quote-gate contrast groups (`all_sem_exact` & `quote_errors > 0`, 0% label noise)
   - Keep unanimous 3-of-3 `triple_consensus` and deterministic `rule6_pp_*` groups
   - Keep explicit `false_self_links > 0`, `regional_null_issuer`, and quote-error contrast groups
   - Purge noisy 2-of-3 `majority_*` pure-semantic disagreement groups unless independently
     confirmed by White Circle's blind legal-grounding checklist (`wc_winner > wc_loser`).
4. Score unique completions in 200-row chunks via Halo 1.3.1's native `halo run score-offline-grpo`
   (`source: whitecircle`, 5-item `PasalCrossRef Legal Grounding` checklist, `max_concurrency: 2`,
   `max_retries: 8`) and combine `r_total = r_det + 0.5 * r_whitecircle`.
5. Drop singleton/tied zero-variance groups, verify zero ref-count/length skew, and emit
   `grpo_train_v2_clean.jsonl` (`prompt`, `completions`, `rewards`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
CODE_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(CODE_DIR))
from scorer import _prf, score_item  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score_legal_completion(gold_item: dict[str, Any], raw_text: str) -> tuple[float, dict[str, Any]]:
    sc = score_item(gold_item, raw_text)
    if not sc["parsed_json_valid"]:
        return -1.0, {
            "grounded_exact": False,
            "semantic_exact": False,
            "grounded_f1": 0.0,
            "quote_errors": 0,
            "false_self_links": 0,
            "parsed_json_valid": False,
            "raw_json_valid": False,
        }
    prf = _prf(sc["tp_grounded"], sc["fp_grounded"], sc["fn_grounded"])
    f1_unit = prf["f1"] / 100.0
    quote_errors = int(sc["evidence_total"] - sc["evidence_passed"])
    false_self = int(sc["false_self_links"])
    raw_pen = 0.2 if not sc["raw_json_valid"] else 0.0
    r = (1.0 if sc["grounded_exact"] else 0.0) + 0.5 * f1_unit - 0.4 * quote_errors - 0.8 * false_self - raw_pen
    return round(r, 6), {
        "grounded_exact": bool(sc["grounded_exact"]),
        "semantic_exact": bool(sc["semantic_exact"]),
        "grounded_f1": round(f1_unit, 4),
        "quote_errors": quote_errors,
        "false_self_links": false_self,
        "parsed_json_valid": True,
        "raw_json_valid": bool(sc["raw_json_valid"]),
        "gate_failures": sc["gate_failures"],
    }


def combine_verifiable_and_whitecircle(
    clean_legal_groups: list[dict[str, Any]],
    wc_chunk_outputs: list[Path],
    preserve_groups: list[dict[str, Any]],
    *,
    wc_weight: float = 0.5,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    wc_scores: dict[str, dict[str, float]] = {}
    for out_p in sorted(wc_chunk_outputs):
        for row in load_jsonl(out_p):
            rid = row["id"]
            wc_scores.setdefault(rid, {})
            for comp, score in zip(row["completions"], row["rewards"], strict=True):
                wc_scores[rid][comp[0]["content"]] = float(score)

    grpo_rows: list[dict[str, Any]] = []
    tier_kept: Counter[str] = Counter()
    for row in clean_legal_groups:
        t2wc = wc_scores.get(row["id"], {})
        kept_comps, comb_rews = [], []
        for txt, r_det in zip(row["completions_text"], row["det_rewards"], strict=True):
            if txt not in t2wc:
                continue
            kept_comps.append([{"role": "assistant", "content": txt}])
            comb_rews.append(round(float(r_det) + wc_weight * t2wc[txt], 6))
        if len(kept_comps) < 2 or (max(comb_rews) - min(comb_rews)) <= 1e-6:
            continue
        tier_kept[str(row.get("keep_tier", "legal"))] += 1
        grpo_rows.append({"prompt": row["prompt"], "completions": kept_comps, "rewards": comb_rews})

    pres_kept = 0
    for pr in preserve_groups:
        rews = [float(x) for x in pr["rewards"]]
        if len(rews) >= 2 and (max(rews) - min(rews)) > 1e-6:
            pres_kept += 1
            grpo_rows.append({"prompt": pr["prompt"], "completions": pr["completions"], "rewards": rews})

    rng = random.Random(seed)
    rng.shuffle(grpo_rows)
    return grpo_rows, {
        "total_groups": len(grpo_rows),
        "total_completions": sum(len(r["completions"]) for r in grpo_rows),
        "legal_groups_kept": sum(tier_kept.values()),
        "preserve_groups_kept": pres_kept,
        "tier_kept": dict(tier_kept),
        "wc_weight": wc_weight,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clean-legal", type=Path, required=True)
    p.add_argument("--wc-dir", type=Path, required=True)
    p.add_argument("--preserve", type=Path, required=True)
    p.add_argument("--wc-weight", type=float, default=0.5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    rows, meta = combine_verifiable_and_whitecircle(
        load_jsonl(args.clean_legal),
        list(args.wc_dir.glob("chunk_*_out.jsonl")),
        load_jsonl(args.preserve),
        wc_weight=args.wc_weight,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    meta["sha256"] = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
