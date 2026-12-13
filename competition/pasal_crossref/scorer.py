"""Order-independent, evidence-grounded scorer for PasalCrossRef (V3).

Metrics reported:
- raw_json_valid_rate: valid JSON without fence stripping (diagnostic only)
- parsed_json_valid_rate: valid JSON after shared fence stripping
- grounded_exact_match (HEADLINE): exact set match on normalized citation tuples
  AND every predicted reference passes the deterministic evidence gate
- semantic_exact_match: exact set match ignoring evidence gate (diagnostic)
- target_exact_match & target_prf: relation/scope-agnostic target matching
  (fair diagnostic for legacy relation-less extractors and schema-robustness checks)
- ext_work_exact_match & ext_work_prf: external (type, number, year) work-level matching
- micro_precision / micro_recall / micro_f1 (grounded & semantic)
- negative_exact_rate: exact empty-list accuracy on true-negative items
- evidence_pass_rate: fraction of predicted references passing quote + anchor gates
- false_self_link_rate: external references mistakenly labeled as target_kind='self'
- paired_family_bootstrap_ci: 95% CI grouped by law family (never treating seeds as independent laws)

V3 fixes:
- Pre-1945 statutory years supported (1800 <= year <= 2035) for binding colonial Staatsblad/BW.
- Symmetric regional prefix normalization across PERGUB, PERBUP, PERWALI, PERDAIS, PERDASUS
  (and PERBAN stray 'peraturan ' prefix cleanup) so stylistic prefix variants never penalize EM.
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from typing import Any

from schema import (
    INSTRUMENT_TYPES,
    NATIONAL_NO_ISSUER_TYPES,
    OPERATIVE_RELATIONS,
    RELATIONS,
    SCOPES,
    TARGET_KINDS,
    _TYPE_ALIASES,
    normalize_ws_quote,
    strip_json_fences,
)

# ------------------------------------------------------------------ normalizers


def norm_type(val: Any) -> str | None:
    if val is None:
        return None
    s = re.sub(r"\s+", " ", str(val).strip()).upper().replace("-", "_")
    if not s or s in ("NULL", "NONE"):
        return None
    s = _TYPE_ALIASES.get(s, _TYPE_ALIASES.get(s.replace("_", " "), s))
    return s if s in INSTRUMENT_TYPES else s


def norm_number(val: Any) -> str | None:
    if val is None:
        return None
    s = re.sub(r"\s+", "", str(val).strip()).lower()
    if not s or s in ("null", "none"):
        return None
    s = re.sub(r"^0+(?=\d)", "", s)
    return s or None


def norm_year(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if 1800 <= val <= 2035 else None
    m = re.search(r"\b(18\d{2}|19\d{2}|20\d{2})\b", str(val))
    if not m:
        return None
    yr = int(m.group(1))
    return yr if 1800 <= yr <= 2035 else None


def norm_issuer(val: Any, instrument_type: str | None = None) -> str | None:
    if val is None:
        return None
    s = normalize_ws_quote(str(val))
    if not s or s in ("null", "none", "nasional", "republik indonesia"):
        return None
    # Clean accidental slug prefixes (e.g. "prov-jambi", "pergub-prov-jambi", "kab-bogor")
    s = re.sub(r"^(?:perda|pergub|perbup|perwali|qanun)[-\s]+", "", s)
    s = re.sub(r"\bprov-", "provinsi ", s)
    s = re.sub(r"\bkab-", "kabupaten ", s)
    s = re.sub(r"\bkota-", "kota ", s)
    s = s.replace("-", " ")
    s = re.sub(r"\brepublik indonesia\b", "", s)
    s = re.sub(r"\bkab\.\s*", "kabupaten ", s)
    s = re.sub(r"\bprov\.\s*", "provinsi ", s)
    s = re.sub(r"\bwalikota\b", "wali kota", s)
    # Ministry normalization (PERMEN / KEPMEN)
    if instrument_type in ("PERMEN", "KEPMEN"):
        s = re.sub(r"^(?:peraturan|keputusan)\s+", "", s)
        s = re.sub(r"^(?:kementerian|menteri)\s+", "", s)
    # Agency normalization (PERBAN): strip accidental leading "peraturan " or "kepala "
    elif instrument_type == "PERBAN":
        s = re.sub(r"^peraturan\s+", "", s)
        s = re.sub(r"^kepala\s+", "", s)
    # Regional instrument types whose type_code already encodes province/kabupaten/kota:
    elif instrument_type in ("PERGUB", "PERDAIS", "PERDASUS"):
        s = re.sub(r"^provinsi\s+", "", s)
        s = re.sub(r"^daerah khusus ibu\s*kota\s+", "dki ", s)
    elif instrument_type == "PERBUP":
        s = re.sub(r"^kabupaten\s+", "", s)
    elif instrument_type == "PERWALI":
        s = re.sub(r"^kota\s+", "", s)
    elif instrument_type == "PERDA":
        s = re.sub(r"^daerah khusus ibu\s*kota\s+", "dki ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,.;:-")
    return s or None


def _norm_range_str(val: Any, prefix_re: str, *, upper: bool = False, lower: bool = False) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("null", "none"):
        return None
    s = re.sub(prefix_re, "", s, flags=re.I)
    s = re.sub(r"\s*(?:sampai\s+dengan|s\.?\s*/?\s*d\.?|[–—])\s*", "-", s, flags=re.I)
    s = re.sub(r"[().,\s]+", "", s)
    if not s:
        return None
    if upper:
        s = s.upper()
    elif lower:
        s = s.lower()
    return s


def norm_pasal(val: Any) -> str | None:
    return _norm_range_str(val, r"\bpasal\b", upper=True)


def norm_ayat(val: Any) -> str | None:
    return _norm_range_str(val, r"\bayat\b", lower=True)


def norm_huruf(val: Any) -> str | None:
    return _norm_range_str(val, r"\bhuruf\b", lower=True)


def norm_angka(val: Any) -> str | None:
    return _norm_range_str(val, r"\bangka\b", lower=True)


def norm_relation(val: Any) -> str | None:
    if val is None:
        return None
    s = re.sub(r"\s+", "_", str(val).strip().lower())
    return s if s in RELATIONS else s


def norm_scope(val: Any, relation: str | None) -> str | None:
    if relation not in OPERATIVE_RELATIONS:
        return None
    if val is None:
        return "unknown"
    s = str(val).strip().lower()
    return s if s in SCOPES else s


def norm_target_kind(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    return s if s in TARGET_KINDS else s


def canonical_tuple(ref: dict[str, Any]) -> tuple[Any, ...]:
    rel = norm_relation(ref.get("relation"))
    tk = norm_target_kind(ref.get("target_kind"))
    sc = norm_scope(ref.get("scope"), rel)
    if tk == "self":
        itype, num, yr, iss = None, None, None, None
    else:
        itype = norm_type(ref.get("instrument_type"))
        num = None if itype == "UUD" else norm_number(ref.get("number"))
        yr = norm_year(ref.get("year"))
        iss = None if itype in NATIONAL_NO_ISSUER_TYPES else norm_issuer(ref.get("issuer_region"), itype)
    return (
        rel,
        sc,
        tk,
        itype,
        num,
        yr,
        iss,
        norm_pasal(ref.get("pasal")),
        norm_ayat(ref.get("ayat")),
        norm_huruf(ref.get("huruf")),
        norm_angka(ref.get("angka")),
    )


def target_tuple(t: tuple[Any, ...]) -> tuple[Any, ...]:
    """Relation- and scope-agnostic target tuple: (tk, itype, num, yr, iss, pasal, ayat, huruf, angka)."""
    return t[2:]


def target_no_issuer_tuple(t: tuple[Any, ...]) -> tuple[Any, ...]:
    """Relation-, scope-, and issuer-agnostic tuple for schema-sensitivity diagnostics."""
    return (t[2], t[3], t[4], t[5], t[7], t[8], t[9], t[10])


def ext_work_tuple(t: tuple[Any, ...]) -> tuple[Any, ...] | None:
    """External work identity (itype, num, yr), or None for self refs."""
    if t[2] != "external":
        return None
    return (t[3], t[4], t[5])


# ------------------------------------------------------------------ evidence gate


def _token_in_quote(quote_norm: str, tok: str) -> bool:
    if not tok:
        return True
    parts = tok.split("-") if "-" in tok else [tok]
    for p in parts:
        p_l = p.lower()
        body = re.escape(p_l)
        if not re.search(rf"(?<![0-9a-z])0*{body}(?![0-9a-z])", quote_norm):
            return False
    return True


def check_evidence(
    ref: dict[str, Any],
    source_text: str,
    current_pasal: str | None = None,
    section: str | None = None,
) -> list[str]:
    """Deterministic grounding check. Returns list of failure reasons (empty = pass)."""
    if not isinstance(ref, dict):
        return ["ref_not_dict"]
    ev = ref.get("evidence")
    if not isinstance(ev, str) or not ev.strip():
        return ["empty_evidence"]
    q = normalize_ws_quote(ev)
    src = normalize_ws_quote(source_text)
    if len(q) < 4:
        return ["evidence_too_short"]
    if q not in src:
        return ["evidence_not_in_text"]

    reasons: list[str] = []
    rel = norm_relation(ref.get("relation"))
    tk = norm_target_kind(ref.get("target_kind"))
    if rel not in RELATIONS:
        reasons.append("invalid_relation")
    if tk not in TARGET_KINDS:
        reasons.append("invalid_target_kind")

    if tk == "self":
        p, a, h, ag = norm_pasal(ref.get("pasal")), norm_ayat(ref.get("ayat")), norm_huruf(ref.get("huruf")), norm_angka(ref.get("angka"))
        if not any((p, a, h, ag)):
            reasons.append("self_without_provision")
        cur_p = norm_pasal(current_pasal)
        if p and (p != cur_p or not any((a, h, ag))):
            if not _token_in_quote(q, p):
                reasons.append("pasal_not_in_evidence")
        if a and not _token_in_quote(q, a):
            reasons.append("ayat_not_in_evidence")
        if h and not _token_in_quote(q, h):
            reasons.append("huruf_not_in_evidence")
        if ag and not _token_in_quote(q, ag):
            reasons.append("angka_not_in_evidence")
    elif tk == "external":
        itype = norm_type(ref.get("instrument_type"))
        num = norm_number(ref.get("number"))
        yr = norm_year(ref.get("year"))
        if itype not in INSTRUMENT_TYPES:
            reasons.append("invalid_instrument_type")
        # Inside pasal_perubahan, a substantive cross-ref inside a quoted amended article
        # inherits the lead amended instrument from full source_text even if its local evidence
        # only quotes "sebagaimana dimaksud dalam Pasal 5 ayat (2)".
        anchor_text = src if (section == "pasal_perubahan" and rel == "merujuk" and any((ref.get("pasal"), ref.get("ayat")))) else q
        if itype == "UUD":
            if "1945" not in anchor_text and "undang-undang dasar" not in anchor_text and "uud" not in anchor_text:
                reasons.append("uud_not_in_evidence")
        else:
            if yr is None or str(yr) not in anchor_text:
                reasons.append("year_not_in_evidence")
            if num is None or not _token_in_quote(anchor_text, num):
                reasons.append("number_not_in_evidence")
        p, a, h, ag = norm_pasal(ref.get("pasal")), norm_ayat(ref.get("ayat")), norm_huruf(ref.get("huruf")), norm_angka(ref.get("angka"))
        if p and not _token_in_quote(q, p):
            if not any((a, h, ag)):
                reasons.append("pasal_not_in_evidence")
        if a and not _token_in_quote(q, a):
            reasons.append("ayat_not_in_evidence")
        if h and not _token_in_quote(q, h):
            reasons.append("huruf_not_in_evidence")
        if ag and not _token_in_quote(q, ag):
            reasons.append("angka_not_in_evidence")

    return reasons


# ------------------------------------------------------------------ scoring


def score_item(gold_item: dict[str, Any], raw_output: str) -> dict[str, Any]:
    parsed, raw_valid, err = strip_json_fences(raw_output)
    source_text = gold_item["text"]
    current_pasal = gold_item.get("current_pasal")
    gold_refs = gold_item["references"]
    gold_set = {canonical_tuple(r) for r in gold_refs}
    gold_tgt_set = {target_tuple(g) for g in gold_set}
    gold_noiss_set = {target_no_issuer_tuple(g) for g in gold_set}
    gold_ext_works = {w for w in (ext_work_tuple(g) for g in gold_set) if w is not None}

    if parsed is None:
        return {
            "id": gold_item["id"],
            "family_id": gold_item["family_id"],
            "raw_json_valid": False,
            "parsed_json_valid": False,
            "parse_error": err,
            "grounded_exact": False,
            "semantic_exact": False,
            "target_exact": False,
            "norel_noiss_exact": False,
            "ext_work_exact": False,
            "is_negative": len(gold_set) == 0,
            "gold_count": len(gold_set),
            "pred_count": 0,
            "grounded_pred_count": 0,
            "tp_grounded": 0,
            "fp_grounded": 0,
            "fn_grounded": len(gold_set),
            "tp_semantic": 0,
            "fp_semantic": 0,
            "fn_semantic": len(gold_set),
            "tp_target": 0,
            "fp_target": 0,
            "fn_target": len(gold_tgt_set),
            "tp_ext_work": 0,
            "fp_ext_work": 0,
            "fn_ext_work": len(gold_ext_works),
            "evidence_passed": 0,
            "evidence_total": 0,
            "false_self_links": 0,
            "gate_failures": [],
        }

    pred_refs = parsed.get("references") or []
    all_tuples: set[tuple[Any, ...]] = set()
    grounded_tuples: set[tuple[Any, ...]] = set()
    ev_passed = 0
    ev_total = 0
    gate_failures: list[str] = []

    for r in pred_refs:
        if not isinstance(r, dict):
            ev_total += 1
            gate_failures.append("ref_not_dict")
            continue
        ev_total += 1
        t = canonical_tuple(r)
        all_tuples.add(t)
        reasons = check_evidence(r, source_text, current_pasal=current_pasal, section=gold_item.get("section"))
        if not reasons:
            ev_passed += 1
            grounded_tuples.add(t)
        else:
            gate_failures.extend(reasons)

    # Detect false self-links: predicted self on a pasal/ayat that gold marks as external
    gold_ext_provisions = {
        (g[7], g[8], g[9], g[10]) for g in gold_set if g[2] == "external" and g[7] is not None
    }
    gold_self_provisions = {
        (g[7], g[8], g[9], g[10]) for g in gold_set if g[2] == "self"
    }
    false_self = sum(
        1 for p in all_tuples
        if p[2] == "self" and (p[7], p[8], p[9], p[10]) in gold_ext_provisions and (p[7], p[8], p[9], p[10]) not in gold_self_provisions
    )

    tp_g = len(grounded_tuples & gold_set)
    fp_g = len(grounded_tuples - gold_set) + (ev_total - ev_passed)
    fn_g = len(gold_set - grounded_tuples)

    tp_s = len(all_tuples & gold_set)
    fp_s = len(all_tuples - gold_set)
    fn_s = len(gold_set - all_tuples)

    pred_tgt_set = {target_tuple(p) for p in all_tuples}
    pred_noiss_set = {target_no_issuer_tuple(p) for p in all_tuples}
    pred_ext_works = {w for w in (ext_work_tuple(p) for p in all_tuples) if w is not None}

    tp_t = len(pred_tgt_set & gold_tgt_set)
    fp_t = len(pred_tgt_set - gold_tgt_set)
    fn_t = len(gold_tgt_set - pred_tgt_set)

    tp_w = len(pred_ext_works & gold_ext_works)
    fp_w = len(pred_ext_works - gold_ext_works)
    fn_w = len(gold_ext_works - pred_ext_works)

    all_ev_ok = (ev_passed == ev_total)
    semantic_exact = (all_tuples == gold_set)
    grounded_exact = semantic_exact and all_ev_ok

    return {
        "id": gold_item["id"],
        "family_id": gold_item["family_id"],
        "raw_json_valid": raw_valid,
        "parsed_json_valid": True,
        "parse_error": None,
        "grounded_exact": grounded_exact,
        "semantic_exact": semantic_exact,
        "target_exact": pred_tgt_set == gold_tgt_set,
        "norel_noiss_exact": pred_noiss_set == gold_noiss_set,
        "ext_work_exact": pred_ext_works == gold_ext_works,
        "is_negative": len(gold_set) == 0,
        "gold_count": len(gold_set),
        "pred_count": len(all_tuples),
        "grounded_pred_count": len(grounded_tuples),
        "tp_grounded": tp_g,
        "fp_grounded": fp_g,
        "fn_grounded": fn_g,
        "tp_semantic": tp_s,
        "fp_semantic": fp_s,
        "fn_semantic": fn_s,
        "tp_target": tp_t,
        "fp_target": fp_t,
        "fn_target": fn_t,
        "tp_ext_work": tp_w,
        "fp_ext_work": fp_w,
        "fn_ext_work": fn_w,
        "evidence_passed": ev_passed,
        "evidence_total": ev_total,
        "false_self_links": false_self,
        "gate_failures": gate_failures,
    }


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    r = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"precision": round(p * 100, 4), "recall": round(r * 100, 4), "f1": round(f1 * 100, 4)}


def aggregate_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    negs = [r for r in rows if r["is_negative"]]
    pos = [r for r in rows if not r["is_negative"]]
    ev_tot = sum(r["evidence_total"] for r in rows)
    ev_ok = sum(r["evidence_passed"] for r in rows)
    tp_g = sum(r["tp_grounded"] for r in rows)
    fp_g = sum(r["fp_grounded"] for r in rows)
    fn_g = sum(r["fn_grounded"] for r in rows)
    tp_s = sum(r["tp_semantic"] for r in rows)
    fp_s = sum(r["fp_semantic"] for r in rows)
    fn_s = sum(r["fn_semantic"] for r in rows)
    tp_t = sum(r.get("tp_target", 0) for r in rows)
    fp_t = sum(r.get("fp_target", 0) for r in rows)
    fn_t = sum(r.get("fn_target", 0) for r in rows)
    tp_w = sum(r.get("tp_ext_work", 0) for r in rows)
    fp_w = sum(r.get("fp_ext_work", 0) for r in rows)
    fn_w = sum(r.get("fn_ext_work", 0) for r in rows)
    gate_counts = Counter(g for r in rows for g in r["gate_failures"])

    return {
        "n": n,
        "n_families": len({r["family_id"] for r in rows}),
        "raw_json_valid_pct": round(100 * sum(r["raw_json_valid"] for r in rows) / n, 4),
        "parsed_json_valid_pct": round(100 * sum(r["parsed_json_valid"] for r in rows) / n, 4),
        "grounded_exact_pct": round(100 * sum(r["grounded_exact"] for r in rows) / n, 4),
        "semantic_exact_pct": round(100 * sum(r["semantic_exact"] for r in rows) / n, 4),
        "target_exact_pct": round(100 * sum(r.get("target_exact", False) for r in rows) / n, 4),
        "norel_noiss_exact_pct": round(100 * sum(r.get("norel_noiss_exact", False) for r in rows) / n, 4),
        "ext_work_exact_pct": round(100 * sum(r.get("ext_work_exact", False) for r in rows) / n, 4),
        "positive_grounded_exact_pct": round(100 * sum(r["grounded_exact"] for r in pos) / len(pos), 4) if pos else None,
        "negative_exact_pct": round(100 * sum(r["grounded_exact"] for r in negs) / len(negs), 4) if negs else None,
        "grounded_prf": _prf(tp_g, fp_g, fn_g),
        "semantic_prf": _prf(tp_s, fp_s, fn_s),
        "target_prf": _prf(tp_t, fp_t, fn_t),
        "ext_work_prf": _prf(tp_w, fp_w, fn_w),
        "evidence_pass_pct": round(100 * ev_ok / ev_tot, 4) if ev_tot else 100.0,
        "false_self_links": sum(r["false_self_links"] for r in rows),
        "gate_failure_counts": dict(gate_counts.most_common(10)),
    }


def paired_family_bootstrap_ci(
    rows_base: list[dict[str, Any]],
    rows_cand: list[dict[str, Any]],
    *,
    metric_key: str = "grounded_exact",
    n_boot: int = 10_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired 95% bootstrap CI resampling law families (keeping all items & seeds of a family together)."""
    by_fam_b: dict[str, list[float]] = defaultdict(list)
    by_fam_c: dict[str, list[float]] = defaultdict(list)
    for r in rows_base:
        by_fam_b[str(r["family_id"])].append(float(r[metric_key]))
    for r in rows_cand:
        by_fam_c[str(r["family_id"])].append(float(r[metric_key]))
    fams = sorted(set(by_fam_b) & set(by_fam_c))
    if not fams:
        raise ValueError("No overlapping law families for paired bootstrap")
    b_stats = [(sum(by_fam_b[f]), len(by_fam_b[f])) for f in fams]
    c_stats = [(sum(by_fam_c[f]), len(by_fam_c[f])) for f in fams]
    point_b = sum(s for s, _ in b_stats) / sum(k for _, k in b_stats)
    point_c = sum(s for s, _ in c_stats) / sum(k for _, k in c_stats)
    diff_pp = (point_c - point_b) * 100.0

    rng = random.Random(seed)
    m = len(fams)
    diffs: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(m) for _ in range(m)]
        sb = sum(b_stats[i][0] for i in idxs)
        nb = sum(b_stats[i][1] for i in idxs)
        sc = sum(c_stats[i][0] for i in idxs)
        nc = sum(c_stats[i][1] for i in idxs)
        diffs.append(((sc / nc) - (sb / nb)) * 100.0)
    diffs.sort()
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[int(0.975 * n_boot)]

    wins = ties = losses = 0
    for f in fams:
        mb = sum(by_fam_b[f]) / len(by_fam_b[f])
        mc = sum(by_fam_c[f]) / len(by_fam_c[f])
        if mc > mb + 1e-12:
            wins += 1
        elif mb > mc + 1e-12:
            losses += 1
        else:
            ties += 1

    return {
        "n_families": m,
        "base_pct": round(point_b * 100, 4),
        "cand_pct": round(point_c * 100, 4),
        "diff_pp": round(diff_pp, 4),
        "ci95_lo_pp": round(lo, 4),
        "ci95_hi_pp": round(hi, 4),
        "family_wins": wins,
        "family_ties": ties,
        "family_losses": losses,
    }
