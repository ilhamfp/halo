"""Offline Pasal.id production replay harness for PasalCrossRef (V3 — honest legacy accounting).

Separates two orthogonal metrics so legacy relation-less Pasal.id extractors
(scripts/extract_citations.py and apps/web/src/lib/crossref.ts) are evaluated fairly:
1. Relation-agnostic target metrics (`target_valid_per_1k`, `target_wrong_per_1k`,
   `catalog_resolved_target_valid_per_1k`): scores whether the linked regulation/pasal
   target is genuinely cited in the text, regardless of relation label.
2. Full relation + operative metrics (`valid_grounded_links_per_1k`,
   `valid_operative_links_per_1k`, `unsafe_wrong_links_per_1k`, `false_self_links_per_1k`):
   `unsafe_wrong_links` counts ONLY wrong/hallucinated targets, false self-links, or
   incorrect operative actions/scopes — NEVER valid Mengingat citations from a legacy
   extractor that does not predict a `dasar_hukum` relation label.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any

from schema import OPERATIVE_RELATIONS, strip_json_fences
from scorer import (
    canonical_tuple,
    check_evidence,
    norm_number,
    norm_type,
    norm_year,
    target_tuple,
)

_CODE_TO_TYPE_TEXT = {
    "UUD": "Undang-Undang Dasar Negara Republik Indonesia Tahun 1945",
    "TAP_MPR": "Ketetapan MPR",
    "UU": "Undang-Undang",
    "PERPPU": "Peraturan Pemerintah Pengganti Undang-Undang",
    "PP": "Peraturan Pemerintah",
    "PERPRES": "Peraturan Presiden",
    "PERMEN": "Peraturan Menteri",
    "PERBAN": "Peraturan Badan",
    "PERDA": "Peraturan Daerah",
    "PERGUB": "Peraturan Gubernur",
    "PERBUP": "Peraturan Bupati",
    "PERWALI": "Peraturan Wali Kota",
    "QANUN": "Qanun",
    "PERDAIS": "Peraturan Daerah Istimewa",
    "PERDASUS": "Peraturan Daerah Khusus",
    "KEPPRES": "Keputusan Presiden",
    "INPRES": "Instruksi Presiden",
    "KEPMEN": "Keputusan Menteri",
    "PERMA": "Peraturan Mahkamah Agung",
    "POJK": "Peraturan Otoritas Jasa Keuangan",
    "PBI": "Peraturan Bank Indonesia",
    "PKPU": "Peraturan Komisi Pemilihan Umum",
    "KEPKPU": "Keputusan Komisi Pemilihan Umum",
}


def build_resolve_args(ref: dict[str, Any]) -> tuple[str | None, str | None, int | None, str | None]:
    code = norm_type(ref.get("instrument_type"))
    issuer = ref.get("issuer_region")
    type_text = _CODE_TO_TYPE_TEXT.get(code or "", code)
    if code == "PERMEN" and issuer:
        iss_clean = str(issuer).strip()
        if iss_clean.lower().startswith("menteri "):
            type_text = "Peraturan " + iss_clean
        elif iss_clean.lower().startswith("kementerian "):
            type_text = "Peraturan Menteri " + iss_clean[len("kementerian "):]
        else:
            type_text = f"Peraturan Menteri {iss_clean}"
    elif code == "PERBAN" and issuer:
        type_text = f"Peraturan {issuer}"
    elif code in ("PERDA", "PERGUB", "PERBUP", "PERWALI", "QANUN") and issuer:
        type_text = f"{type_text} {issuer}"
    return type_text, norm_number(ref.get("number")), norm_year(ref.get("year")), issuer


def replay_predictions(
    gold_items: list[dict[str, Any]],
    preds_by_id: dict[str, str],
    *,
    work_index: Any | None = None,
    seconds_total: float | None = None,
    gpu_usd_per_hour: float = 4.29,
    legacy_no_relation: bool = False,
) -> dict[str, Any]:
    """Compute Pasal.id production replay metrics per 1,000 legislative units."""
    n = len(gold_items)
    if n == 0:
        return {"n": 0}
    scale = 1000.0 / n
    counts: Counter[str] = Counter()
    res_reasons: Counter[str] = Counter()

    for item in gold_items:
        raw = preds_by_id.get(item["id"], "")
        parsed, _raw_valid, _ = strip_json_fences(raw)
        gold_set = {canonical_tuple(r) for r in item["references"]}
        gold_tgt_set = {target_tuple(g) for g in gold_set}
        gold_ext_provs = {(g[7], g[8], g[9], g[10]) for g in gold_set if g[2] == "external" and g[7] is not None}
        gold_self_provs = {(g[7], g[8], g[9], g[10]) for g in gold_set if g[2] == "self"}

        if parsed is None:
            counts["parse_failures"] += 1
            counts["manual_review_items"] += 1
            continue

        pred_refs = parsed.get("references") or []
        item_needs_review = False
        seen_tuples: set[tuple[Any, ...]] = set()
        seen_tgts: set[tuple[Any, ...]] = set()

        for r in pred_refs:
            if not isinstance(r, dict):
                counts["gate_withheld"] += 1
                item_needs_review = True
                continue
            reasons = check_evidence(r, item["text"], current_pasal=item.get("current_pasal"), section=item.get("section"))
            if reasons:
                counts["gate_withheld"] += 1
                item_needs_review = True
                continue
            t = canonical_tuple(r)
            if t in seen_tuples:
                continue
            seen_tuples.add(t)

            tgt = target_tuple(t)
            is_exact = t in gold_set
            is_tgt_valid = tgt in gold_tgt_set
            is_ext = t[2] == "external"
            is_op = t[0] in OPERATIVE_RELATIONS

            # Target-level (relation-agnostic) accounting — deduplicated by target tuple
            if tgt not in seen_tgts:
                seen_tgts.add(tgt)
                if is_tgt_valid:
                    counts["target_valid_links"] += 1
                else:
                    counts["target_wrong_links"] += 1

            # Relation-aware accounting
            if is_exact:
                counts["valid_grounded_links"] += 1
                if is_ext:
                    counts["valid_external_links"] += 1
                else:
                    counts["valid_internal_links"] += 1
                if is_op:
                    counts["valid_operative_links"] += 1
            else:
                # Unsafe wrong link = wrong target OR wrong operative action/scope.
                # For legacy relation-less extractors, a valid Mengingat target with relation="merujuk"
                # is counted as "relation_untyped_valid_target" rather than an unsafe wrong link!
                if not is_tgt_valid or is_op or (not legacy_no_relation):
                    if not is_tgt_valid or is_op:
                        counts["unsafe_wrong_links"] += 1
                    else:
                        # Valid target, wrong non-operative relation (e.g. merujuk vs dasar_hukum)
                        counts["relation_mismatch_valid_target"] += 1
                else:
                    counts["relation_untyped_valid_target"] += 1

                if is_op:
                    counts["unsafe_operative_links"] += 1
                if not is_ext and (t[7], t[8], t[9], t[10]) in gold_ext_provs and (t[7], t[8], t[9], t[10]) not in gold_self_provs:
                    counts["false_self_links"] += 1

            # Feed grounded external links through Pasal.id's WorkIndex.resolve() if supplied
            if is_ext and work_index is not None:
                tt, num, yr, iss = build_resolve_args(r)
                res = work_index.resolve(
                    type_text=tt,
                    number=num,
                    year=yr,
                    issuer_region=iss,
                    source_work_id=item["work"]["id"],
                    quote=r.get("evidence"),
                    operative=is_op,
                )
                if res.status == "resolved":
                    counts["catalog_resolved_total"] += 1
                    if is_exact:
                        counts["catalog_resolved_exact"] += 1
                    if is_tgt_valid:
                        counts["catalog_resolved_target_valid"] += 1
                    else:
                        counts["catalog_resolved_unsafe_target"] += 1
                else:
                    res_reasons[res.reason or "unresolved"] += 1
                    if res.reason in ("ambiguous", "issuer_conflict", "issuer_unconfirmed", "agency_conflict"):
                        item_needs_review = True

        counts["missed_links"] += len(gold_set - seen_tuples)
        counts["missed_targets"] += len(gold_tgt_set - seen_tgts)
        if item_needs_review:
            counts["manual_review_items"] += 1

    per_1k = {f"{k}_per_1k": round(v * scale, 2) for k, v in counts.items()}
    cost_info: dict[str, Any] = {}
    if seconds_total is not None and seconds_total > 0:
        sec_per_1k = seconds_total * scale
        usd_per_1k = (sec_per_1k / 3600.0) * gpu_usd_per_hour
        cost_info = {
            "seconds_total": round(seconds_total, 2),
            "seconds_per_1k": round(sec_per_1k, 2),
            "articles_per_sec": round(n / seconds_total, 2),
            "usd_per_1k_articles": round(usd_per_1k, 4),
            "gpu_usd_per_hour": gpu_usd_per_hour,
        }
    return {
        "n_articles": n,
        "legacy_no_relation": legacy_no_relation,
        "raw_counts": dict(counts),
        "per_1k": per_1k,
        "catalog_unresolved_reasons": dict(res_reasons.most_common(10)),
        "serving_cost": cost_info,
    }
