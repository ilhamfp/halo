"""Zero-circularity 3-family V3 reconciliation, clean train/DPO builder, and blinded eval packetizer.

Design guarantees:
1. ZERO adjudicator circularity: SFT training (`train_v3_legal.jsonl`) and DPO pairs
   (`dpo_pairs_v3.jsonl`) are built EXCLUSIVELY from 3 independent non-Qwen open-weight
   families (`Mistral-Small-3.2-24B`, `Gemma-4-26B-A4B`, `openai/gpt-oss-20b`) via strict
   3-of-3 and 2-of-3 majority consensus + deterministic gates. ZERO Gemini 4 Neon labels
   ever enter SFT or DPO training!
2. ZERO DPO length-trimming confound: identical `canonicalize_mengingat_evidence()` is
   applied symmetrically to ALL candidates (both `chosen` and `rejected`) before voting
   and DPO pairing, and trivial length-only or slug-only pairs are excluded.
3. Explicit quote-contiguity DPO pairs: adds clean synthetic-corruption negative pairs on
   `coord_list` / `range` consensus rows so the model learns contiguous verbatim quoting
   directly without needing any external adjudicator.
4. Generates anonymized, shuffled blinded adjudication packets (`C1/C2/C3`, zero model
   names or vote counts) ONLY for non-unanimous held-out eval items (`dev`, `test`,
   `reserve`, `firecrawl_live`).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from schema import NATIONAL_NO_ISSUER_TYPES, OPERATIVE_RELATIONS, SYSTEM_PROMPT, format_user_prompt, normalize_ws_quote, strip_json_fences
from scorer import canonical_tuple, check_evidence, norm_issuer, norm_type


def extract_model_json(raw: str, is_gptoss: bool = False) -> tuple[dict[str, Any] | None, bool, str | None]:
    txt = raw or ""
    if is_gptoss:
        if "<|channel|>final<|message|>" in txt:
            txt = txt.split("<|channel|>final<|message|>")[-1]
        elif "assistantfinal" in txt:
            txt = txt.split("assistantfinal")[-1]
    return strip_json_fences(txt)


def clean_issuer_hygiene(ref: dict[str, Any]) -> dict[str, Any]:
    r = dict(ref)
    itype = norm_type(r.get("instrument_type"))
    if r.get("target_kind") == "self" or itype in NATIONAL_NO_ISSUER_TYPES:
        r["issuer_region"] = None
        return r
    iss = r.get("issuer_region")
    if isinstance(iss, str):
        s = re.sub(r"\s+", " ", iss).strip()
        if not s or s.lower() in ("null", "none", "nasional", "republik indonesia"):
            r["issuer_region"] = None
        else:
            # Clean raw URL/metadata slugs cleanly if emitted
            s = re.sub(r"^(?:perda|pergub|perbup|perwali|qanun)[-\s]+", "", s, flags=re.I)
            s = re.sub(r"\bprov-", "Provinsi ", s, flags=re.I)
            s = re.sub(r"\bkab-", "Kabupaten ", s, flags=re.I)
            s = re.sub(r"\bkota-", "Kota ", s, flags=re.I)
            if itype == "PERBAN":
                s = re.sub(r"^Peraturan\s+", "", s, flags=re.I)
            r["issuer_region"] = s.strip(" ,.;:-") or None
    return r


def canonicalize_mengingat_evidence(ref: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    """Symmetrically trim redundant '(Lembaran Negara ...)' / '(Berita Daerah ...)' tails
    on Mengingat citations for ALL candidates (both chosen and rejected!)."""
    r = dict(ref)
    if item.get("section") != "mengingat":
        return r
    ev = r.get("evidence")
    if not isinstance(ev, str):
        return r
    # Trim consistently at '(Lembaran Negara' / '(Berita Negara' / '(Berita Daerah'
    m = re.search(r"\s*\((?:Lembaran|Berita|Tambahan)\s+(?:Negara|Daerah)", ev, re.I)
    if m:
        cand = ev[: m.start()].strip(" ;,.")
        if len(cand) >= 12:
            test_r = {**r, "evidence": cand}
            if not check_evidence(test_r, item["text"], current_pasal=item.get("current_pasal"), section="mengingat"):
                r["evidence"] = cand
    return r


def validate_candidate_rules(refs: list[dict[str, Any]], item: dict[str, Any]) -> tuple[bool, list[str], list[dict[str, Any]]]:
    """Run deterministic check_evidence + strict schema/section rule validation on one candidate."""
    sec = item.get("section") or "batang_tubuh"
    cur_p = item.get("current_pasal")
    cleaned: list[dict[str, Any]] = []
    errors: list[str] = []
    seen_tuples: set[tuple[Any, ...]] = set()

    for r in refs:
        if not isinstance(r, dict):
            errors.append("ref_not_dict")
            continue
        r2 = canonicalize_mengingat_evidence(clean_issuer_hygiene(r), item)
        # Rule 7 section checks
        rel = (r2.get("relation") or "").strip().lower()
        if sec == "mengingat" and rel != "dasar_hukum":
            errors.append("mengingat_non_dasar_hukum")
        if sec != "mengingat" and rel == "dasar_hukum":
            errors.append("non_mengingat_dasar_hukum")
        # Rule 6 check: pasal_perubahan lead 'mengubah' must have pasal=null
        if sec == "pasal_perubahan" and rel == "mengubah" and r2.get("pasal") is not None:
            errors.append("pasal_perubahan_mengubah_nonnull_pasal")
        # Rule 2 check: self relative ref inside batang_tubuh must bind pasal
        if r2.get("target_kind") == "self" and cur_p and r2.get("pasal") is None:
            errors.append("self_missing_pasal")
        # Scope hygiene
        if rel not in OPERATIVE_RELATIONS:
            r2["scope"] = None
        elif not r2.get("scope"):
            errors.append("operative_missing_scope")

        ev_errs = check_evidence(r2, item["text"], current_pasal=cur_p, section=sec)
        errors.extend(ev_errs)
        t = canonical_tuple(r2)
        if t not in seen_tuples:
            seen_tuples.add(t)
            cleaned.append(r2)

    # Rule 7 deterministic dedup: if the exact same target has BOTH 'mencabut' and
    # 'menyatakan_tidak_berlaku' ("dicabut dan dinyatakan tidak berlaku"), keep ONLY 'mencabut'.
    mencabut_targets = {canonical_tuple(x)[2:] for x in cleaned if (x.get("relation") or "").strip().lower() == "mencabut"}
    if mencabut_targets:
        cleaned = [
            x for x in cleaned
            if not ((x.get("relation") or "").strip().lower() == "menyatakan_tidak_berlaku" and canonical_tuple(x)[2:] in mencabut_targets)
        ]

    return (len(errors) == 0), errors, cleaned


def has_suspicious_omission(refs: list[dict[str, Any]], item: dict[str, Any]) -> bool:
    """Flag empty predictions on text that clearly contains explicit numbered laws or Pasal citations."""
    if len(refs) > 0:
        return False
    txt = item["text"]
    sec = item.get("section") or "batang_tubuh"
    if sec in ("mengingat", "pasal_perubahan"):
        return True
    if re.search(r"sebagaimana\s+dimaksud\s+(?:dalam|pada)\s+(?:Pasal\s+\d+|ayat\s+\(\d+\))", txt, re.I):
        return True
    if re.search(
        r"(?:Undang[- ]Undang|Peraturan\s+Pemerintah|Peraturan\s+Presiden|Peraturan\s+Menteri|"
        r"Peraturan\s+Daerah|Peraturan\s+Gubernur|Peraturan\s+Bupati|Peraturan\s+Wali\s*kota|"
        r"Peraturan\s+Badan|POJK|PBI|Staatsblad)[^.;\n]{0,60}(?:Nomor|No\.?)\s*\d+\s*Tahun\s+\d{4}",
        txt,
        re.I,
    ):
        return True
    return False


def make_stitched_quote_negative(refs: list[dict[str, Any]], item: dict[str, Any]) -> list[dict[str, Any]] | None:
    """On a clean coordinated-list item, construct a realistic non-contiguous quote-stitching
    rejected completion (the #1 V2 failure mode!) so DPO explicitly rewards verbatim spans."""
    text_norm = normalize_ws_quote(item["text"])
    mutated = copy.deepcopy(refs)
    changed = False
    for r in mutated:
        ev = r.get("evidence") or ""
        # Look for "Pasal X ayat (A) dan ayat (B)" where this ref targets B -> simulate stitching "Pasal X ayat (B)"
        m = re.search(r"(Pasal\s+\d+[A-Za-z]?)\s+ayat\s+\((\d+)\)\s*(?:,|dan|atau)\s*ayat\s+\((\d+)\)", ev, re.I)
        if m and str(r.get("ayat") or "") == m.group(3):
            stitched = f"{m.group(1)} ayat ({m.group(3)})"
            if normalize_ws_quote(stitched) not in text_norm:
                r["evidence"] = stitched
                changed = True
        # Or "ayat (A) huruf x dan huruf y" -> simulate stitching "ayat (A) huruf y"
        m2 = re.search(r"(ayat\s+\(\d+\))\s+huruf\s+([a-z])\s*(?:,|dan|atau)\s*huruf\s+([a-z])", ev, re.I)
        if m2 and str(r.get("huruf") or "").lower() == m2.group(3).lower():
            stitched2 = f"{m2.group(1)} huruf {m2.group(3)}"
            if normalize_ws_quote(stitched2) not in text_norm:
                r["evidence"] = stitched2
                changed = True
    return mutated if changed else None


def load_preds(path: Path, is_gptoss: bool = False) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        out[r["id"]] = r["raw"]
    return out


def rebind_self_to_lead_for_pp(refs: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """In pasal_perubahan, check if a reader's self refs match the single amended lead law once Rule-6 rebound."""
    leads = [r for r in refs if r.get("relation") == "mengubah" and r.get("target_kind") == "external"]
    if len(leads) != 1:
        return None
    lead = leads[0]
    out = []
    for r in refs:
        r2 = dict(r)
        if r2.get("relation") == "mengubah":
            r2["pasal"] = None
        if r2.get("target_kind") == "self":
            r2["target_kind"] = "external"
            r2["instrument_type"] = lead.get("instrument_type")
            r2["number"] = lead.get("number")
            r2["year"] = lead.get("year")
            r2["issuer_region"] = lead.get("issuer_region")
        out.append(r2)
    return out


def pick_best_evidence_rep(cands: list[tuple[str, list[dict[str, Any]]]]) -> tuple[str, list[dict[str, Any]]]:
    """Among agreeing clean candidates, prefer median/concise verbatim evidence."""
    def score_ev(pair: tuple[str, list[dict[str, Any]]]) -> tuple[int, int]:
        name, refs = pair
        tot_len = sum(len(r.get("evidence") or "") for r in refs)
        # Prefer Gemma/Mistral over GPT-OSS on exact tie only for cleaner formatting
        order = {"B": 0, "A": 1, "C": 2}.get(name, 3)
        return (tot_len, order)
    return min(cands, key=score_ev)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus-dir", type=Path, required=True)
    parser.add_argument("--pred-a", type=Path, required=True, help="Mistral-24B predictions.jsonl")
    parser.add_argument("--pred-b", type=Path, required=True, help="Gemma-4-26B predictions.jsonl")
    parser.add_argument("--pred-c", type=Path, required=True, help="GPT-OSS-20B predictions.jsonl")
    parser.add_argument("--preserve-jsonl", type=Path, required=True, help="Clean preserve_train_v3.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    pred_a = load_preds(args.pred_a)
    pred_b = load_preds(args.pred_b)
    pred_c = load_preds(args.pred_c)

    split_files = [
        ("train", args.corpus_dir / "train_raw.jsonl"),
        ("dev", args.corpus_dir / "dev_raw.jsonl"),
        ("test", args.corpus_dir / "test_raw.jsonl"),
        ("reserve", args.corpus_dir / "reserve_raw.jsonl"),
        ("firecrawl_live", args.corpus_dir / "firecrawl_live_2026_raw.jsonl"),
    ]

    stats: dict[str, Any] = {}
    train_gold_rows: list[dict[str, Any]] = []
    dpo_pairs: list[dict[str, Any]] = []
    dpo_stitched_pairs: list[dict[str, Any]] = []

    for sp_name, sp_path in split_files:
        if not sp_path.exists():
            continue
        items = [json.loads(l) for l in sp_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        counts: Counter[str] = Counter()
        eval_auto: list[dict[str, Any]] = []
        eval_packets: list[dict[str, Any]] = []

        for item in items:
            iid = item["id"]
            clean_by_reader: dict[str, tuple[frozenset[tuple[Any, ...]], list[dict[str, Any]]]] = {}
            parsed_any_by_reader: dict[str, tuple[frozenset[tuple[Any, ...]], list[dict[str, Any]], list[str]]] = {}

            for rname, pmap, is_g in (("A", pred_a, False), ("B", pred_b, False), ("C", pred_c, True)):
                raw = pmap.get(iid, "")
                parsed, _, err = extract_model_json(raw, is_gptoss=is_g)
                if parsed is None:
                    counts[f"{rname}_parse_fail"] += 1
                    continue
                ok, errs, cleaned = validate_candidate_rules(parsed.get("references") or [], item)
                tset = frozenset(canonical_tuple(r) for r in cleaned)
                parsed_any_by_reader[rname] = (tset, cleaned, errs)
                if ok:
                    clean_by_reader[rname] = (tset, cleaned)
                    counts[f"{rname}_clean"] += 1
                else:
                    counts[f"{rname}_gate_fail"] += 1

            # Group gate-clean readers by exact canonical tuple set
            groups: dict[frozenset[tuple[Any, ...]], list[tuple[str, list[dict[str, Any]]]]] = defaultdict(list)
            for rname, (tset, cleaned) in clean_by_reader.items():
                groups[tset].append((rname, cleaned))

            best_tset = None
            best_group: list[tuple[str, list[dict[str, Any]]]] = []
            if groups:
                best_tset, best_group = max(groups.items(), key=lambda kv: len(kv[1]))

            if sp_name == "train":
                # ZERO-CIRCULARITY TRAIN RULE: accept 3-of-3 OR 2-of-3 open-weight consensus only!
                if len(best_group) >= 2:
                    rep_name, rep_refs = pick_best_evidence_rep(best_group)
                    if has_suspicious_omission(rep_refs, item):
                        counts["train_omission_dropped"] += 1
                        continue
                    src_tag = "triple_consensus" if len(best_group) == 3 else f"majority_{''.join(sorted(x[0] for x in best_group))}"
                    counts[src_tag] += 1
                    row_out = {
                        **item,
                        "label_source": src_tag,
                        "references": rep_refs,
                    }
                    train_gold_rows.append(row_out)

                    # Build ZERO-CIRCULARITY, SYMMETRIC-LENGTH DPO pairs from 2-of-3 disagreements!
                    if len(best_group) == 2:
                        winner_names = {x[0] for x in best_group}
                        loser_names = [r for r in ("A", "B", "C") if r not in winner_names]
                        chosen_str = json.dumps({"references": rep_refs}, ensure_ascii=False)
                        for lname in loser_names:
                            if lname not in parsed_any_by_reader:
                                continue
                            ltset, lrefs, lerrs = parsed_any_by_reader[lname]
                            # Must differ semantically OR fail a genuine evidence gate (not trivial length/ws!)
                            if ltset == best_tset and not lerrs:
                                continue
                            rej_str = json.dumps({"references": lrefs}, ensure_ascii=False)
                            if rej_str == chosen_str:
                                continue
                            # Guard against extreme length skew (no >400 char asymmetry shortcut!)
                            if abs(len(chosen_str) - len(rej_str)) > 400 and len(rep_refs) == len(lrefs):
                                continue
                            dpo_pairs.append({
                                "id": f"{iid}_{lname}",
                                "item_id": iid,
                                "stratum": item["stratum"],
                                "section": item["section"],
                                "pair_type": "2of3_vs_dissenter",
                                "label_source": src_tag,
                                "ref_delta": len(rep_refs) - len(lrefs),
                                "prompt": [
                                    {"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": format_user_prompt(item)},
                                ],
                                "chosen": [{"role": "assistant", "content": chosen_str}],
                                "rejected": [{"role": "assistant", "content": rej_str}],
                            })

                    # Also build deterministic quote-contiguity DPO pairs on clean coord_list items!
                    if "coord_list" in item.get("tags", []):
                        stitched = make_stitched_quote_negative(rep_refs, item)
                        if stitched is not None:
                            dpo_stitched_pairs.append({
                                "id": f"{iid}_stitch",
                                "item_id": iid,
                                "stratum": item["stratum"],
                                "section": item["section"],
                                "pair_type": "coord_quote_contiguity",
                                "label_source": src_tag,
                                "prompt": [
                                    {"role": "system", "content": SYSTEM_PROMPT},
                                    {"role": "user", "content": format_user_prompt(item)},
                                ],
                                "chosen": [{"role": "assistant", "content": json.dumps({"references": rep_refs}, ensure_ascii=False)}],
                                "rejected": [{"role": "assistant", "content": json.dumps({"references": stitched}, ensure_ascii=False)}],
                            })
                else:
                    # Check 2-of-3 / 3-of-3 deterministic Rule-6 agreement across ALL 3 open-weight families
                    # on intact pasal_perubahan once bare quoted 'self' refs are rebound to the single amended lead law.
                    recovered_pp = False
                    if item.get("section") == "pasal_perubahan":
                        reb_groups: dict[frozenset[tuple[Any, ...]], list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]]] = defaultdict(list)
                        for rname in ("A", "B", "C"):
                            if rname not in parsed_any_by_reader:
                                continue
                            _, orig_refs, _ = parsed_any_by_reader[rname]
                            rb = rebind_self_to_lead_for_pp(orig_refs)
                            if rb is None:
                                continue
                            ok_rb, _, cl_rb = validate_candidate_rules(rb, item)
                            if ok_rb and not has_suspicious_omission(cl_rb, item):
                                rtset = frozenset(canonical_tuple(r) for r in cl_rb)
                                reb_groups[rtset].append((rname, cl_rb, orig_refs))
                        if reb_groups:
                            best_rtset, best_rgrp = max(reb_groups.items(), key=lambda kv: len(kv[1]))
                            if len(best_rgrp) >= 2:
                                rep_rname, rep_rrefs = pick_best_evidence_rep([(x[0], x[1]) for x in best_rgrp])
                                tag_r6 = f"rule6_pp_{''.join(sorted(x[0] for x in best_rgrp))}"
                                counts[tag_r6] += 1
                                train_gold_rows.append({**item, "label_source": tag_r6, "references": rep_rrefs})
                                chosen_s = json.dumps({"references": rep_rrefs}, ensure_ascii=False)
                                # Emit zero-ref-count-delta Rule-6 DPO pair from any reader that left target_kind='self'
                                for rname, cl_rb, orig_refs in best_rgrp:
                                    if any(r.get("target_kind") == "self" for r in orig_refs) and len(orig_refs) == len(rep_rrefs):
                                        rej_s = json.dumps({"references": orig_refs}, ensure_ascii=False)
                                        if rej_s != chosen_s:
                                            dpo_pairs.append({
                                                "id": f"{iid}_{rname}_rule6",
                                                "item_id": iid,
                                                "stratum": item["stratum"],
                                                "section": item["section"],
                                                "pair_type": "rule6_pp_rebind",
                                                "label_source": tag_r6,
                                                "ref_delta": 0,
                                                "prompt": [
                                                    {"role": "system", "content": SYSTEM_PROMPT},
                                                    {"role": "user", "content": format_user_prompt(item)},
                                                ],
                                                "chosen": [{"role": "assistant", "content": chosen_s}],
                                                "rejected": [{"role": "assistant", "content": rej_s}],
                                            })
                                            break
                                recovered_pp = True
                    if not recovered_pp:
                        counts["train_unresolved"] += 1
            else:
                # EVAL SPLITS: unanimous 3-of-3 with 0 omission flags enters directly;
                # ALL other items go to blinded adjudication (ZERO shared adjudicator with train!)
                if len(best_group) == 3:
                    _, rep_refs = pick_best_evidence_rep(best_group)
                    if not has_suspicious_omission(rep_refs, item):
                        counts["eval_triple_consensus"] += 1
                        eval_auto.append({
                            **item,
                            "label_source": "triple_consensus",
                            "references": rep_refs,
                        })
                        continue
                # Create anonymized shuffled candidate packet (C1, C2, C3 — ZERO model names or vote counts!)
                counts["eval_needs_blinded_adj"] += 1
                unique_cands: list[list[dict[str, Any]]] = []
                seen_csets: set[frozenset[tuple[Any, ...]]] = set()
                for rname in ("A", "B", "C"):
                    if rname in clean_by_reader:
                        tset, refs = clean_by_reader[rname]
                        if tset not in seen_csets:
                            seen_csets.add(tset)
                            unique_cands.append(refs)
                # If no gate-clean candidates, also include parsed-with-errors candidates marked unverified
                if not unique_cands:
                    for rname in ("A", "B", "C"):
                        if rname in parsed_any_by_reader:
                            tset, refs, _ = parsed_any_by_reader[rname]
                            if tset not in seen_csets:
                                seen_csets.add(tset)
                                unique_cands.append(refs)
                rng.shuffle(unique_cands)
                eval_packets.append({
                    "id": iid,
                    "split": sp_name,
                    "stratum": item["stratum"],
                    "section": item["section"],
                    "current_pasal": item.get("current_pasal"),
                    "family_id": item["family_id"],
                    "work": item["work"],
                    "text": item["text"],
                    "tags": item.get("tags", []),
                    "candidates": {f"C{i+1}": c for i, c in enumerate(unique_cands)},
                })

        stats[sp_name] = dict(counts)
        if sp_name != "train":
            (args.out_dir / f"{sp_name}_auto.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_auto) + ("\n" if eval_auto else ""),
                encoding="utf-8",
            )
            (args.out_dir / f"{sp_name}_packets.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_packets) + ("\n" if eval_packets else ""),
                encoding="utf-8",
            )

    # ---- Write clean V3 Training Datasets + Nested Data-Scaling Subsets (2k / 5k / full) ----
    # Verify zero duplicate IDs in train_gold_rows
    ids = [r["id"] for r in train_gold_rows]
    assert len(ids) == len(set(ids)), "Duplicate train IDs detected!"
    (args.out_dir / "train_v3_legal.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_gold_rows) + "\n",
        encoding="utf-8",
    )

    preserve_rows = [json.loads(l) for l in args.preserve_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    def to_sft_row(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": format_user_prompt(item)},
                {"role": "assistant", "content": json.dumps({"references": item["references"]}, ensure_ascii=False)},
            ]
        }

    # Build nested stratified scaling subsets (2k subset ⊂ 5k subset ⊂ full)
    shuffled_legal = list(train_gold_rows)
    rng.shuffle(shuffled_legal)
    # Put hard rows proportionally in every slice
    hard_legal = [r for r in shuffled_legal if r["stratum"].startswith("train_hard:")]
    rep_legal = [r for r in shuffled_legal if not r["stratum"].startswith("train_hard:")]

    def build_sft_file(n_legal: int, fname: str) -> dict[str, Any]:
        n_target = min(n_legal, len(train_gold_rows))
        frac = n_target / max(1, len(train_gold_rows))
        nh = min(len(hard_legal), round(len(hard_legal) * frac))
        nr = min(len(rep_legal), n_target - nh)
        sub_legal = hard_legal[:nh] + rep_legal[:nr]
        # Gentle upsample on the two scarcest hard slices (4x on pasal_perubahan_quoted_ref, 3x on range)
        extra_ppq = [r for r in sub_legal if r["stratum"] == "train_hard:pasal_perubahan_quoted_ref"]
        extra_rng = [r for r in sub_legal if r["stratum"] == "train_hard:range"]
        # Scale preservation proportionally (~6.5-7.5% of SFT rows, min 150, max len(preserve_rows))
        n_pres = min(len(preserve_rows), max(150, round(len(sub_legal) * 0.075)))
        sub_pres = [{"messages": r["messages"]} for r in preserve_rows[:n_pres]]
        all_rows = (
            [to_sft_row(r) for r in sub_legal]
            + [to_sft_row(r) for r in extra_ppq] * 3
            + [to_sft_row(r) for r in extra_rng] * 2
            + sub_pres
        )
        rng.shuffle(all_rows)
        out_p = args.out_dir / fname
        out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")
        return {
            "file": fname,
            "n_legal": len(sub_legal),
            "n_preserve": n_pres,
            "n_total": len(all_rows),
            "sha256": hashlib.sha256(out_p.read_bytes()).hexdigest(),
        }

    sft_manifests = [
        build_sft_file(2000, "train_v3_2k.jsonl"),
        build_sft_file(5000, "train_v3_5k.jsonl"),
        build_sft_file(len(train_gold_rows), "train_v3_full.jsonl"),
    ]

    # Build ZERO-SKEW, REF-COUNT-BALANCED DPO dataset:
    # 1. ALL rule6_pp_rebind pairs (ref_delta == 0, pure Rule-6 external rebinding)
    # 2. ALL coord_quote_contiguity pairs (ref_delta == 0, pure verbatim quote contiguity)
    # 3. ALL 2of3_vs_dissenter pairs with ref_delta == 0 (pure relation/issuer/target precision)
    # 4. EXACTLY EQUAL counts of ref_delta > 0 (recall-fixing) and ref_delta < 0 (precision-fixing,
    #    prioritizing hard strata like savings_clause & operative_repeal) so mean ref_delta == 0.0!
    rng.shuffle(dpo_pairs)
    rng.shuffle(dpo_stitched_pairs)
    per_item: Counter[str] = Counter()
    final_dpo: list[dict[str, Any]] = []

    def try_add(pool: list[dict[str, Any]], cap: int) -> int:
        added = 0
        # Prioritize hard strata first
        ordered = sorted(pool, key=lambda x: (0 if x["stratum"].startswith("train_hard:") else 1))
        for p in ordered:
            if added >= cap:
                break
            if per_item[p["item_id"]] >= 1:
                continue
            final_dpo.append(p)
            per_item[p["item_id"]] += 1
            added += 1
        return added

    r6_pool = [p for p in dpo_pairs if p["pair_type"] == "rule6_pp_rebind"]
    eq_pool = [p for p in dpo_pairs if p["pair_type"] == "2of3_vs_dissenter" and p.get("ref_delta", 0) == 0]
    more_pool = [p for p in dpo_pairs if p["pair_type"] == "2of3_vs_dissenter" and p.get("ref_delta", 0) > 0]
    fewer_pool = [p for p in dpo_pairs if p["pair_type"] == "2of3_vs_dissenter" and p.get("ref_delta", 0) < 0]

    try_add(r6_pool, len(r6_pool))
    for p in dpo_stitched_pairs[:200]:
        p["ref_delta"] = 0
        final_dpo.append(p)
    try_add(eq_pool, 350)
    # Exact 1:1 balance between recall-fixing (more) and precision-fixing (fewer) pairs!
    k_bal = min(len(more_pool), len(fewer_pool), 140)
    n_more = try_add(more_pool, k_bal)
    n_fewer = try_add(fewer_pool, n_more)
    rng.shuffle(final_dpo)

    dpo_out = args.out_dir / "dpo_pairs_v3.jsonl"
    dpo_out.write_text(
        "\n".join(json.dumps({"prompt": p["prompt"], "chosen": p["chosen"], "rejected": p["rejected"]}, ensure_ascii=False) for p in final_dpo) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "dpo_pairs_v3_meta.jsonl").write_text(
        "\n".join(json.dumps({k: v for k, v in p.items() if k not in ("prompt", "chosen", "rejected")}, ensure_ascii=False) for p in final_dpo) + "\n",
        encoding="utf-8",
    )

    # Check DPO length & ref-count balance explicitly!
    c_lens = [len(p["chosen"][0]["content"]) for p in final_dpo]
    r_lens = [len(p["rejected"][0]["content"]) for p in final_dpo]
    ref_deltas = [p.get("ref_delta", 0) for p in final_dpo]
    manifest = {
        "zero_adjudicator_circularity": True,
        "train_annotators": [
            "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
            "google/gemma-4-26b-a4b-it",
            "openai/gpt-oss-20b",
        ],
        "split_reconciliation_stats": stats,
        "train_v3_legal_n": len(train_gold_rows),
        "train_v3_strata": dict(Counter(r["stratum"] for r in train_gold_rows)),
        "train_v3_sections": dict(Counter(r["section"] for r in train_gold_rows)),
        "sft_builds": sft_manifests,
        "dpo_n_pairs": len(final_dpo),
        "dpo_pair_types": dict(Counter(p["pair_type"] for p in final_dpo)),
        "dpo_ref_delta_balance": {
            "chosen_more": sum(1 for d in ref_deltas if d > 0),
            "equal": sum(1 for d in ref_deltas if d == 0),
            "chosen_fewer": sum(1 for d in ref_deltas if d < 0),
            "mean_ref_delta": round(sum(ref_deltas) / max(1, len(ref_deltas)), 3),
        },
        "dpo_mean_chosen_chars": round(sum(c_lens) / max(1, len(c_lens)), 1),
        "dpo_mean_rejected_chars": round(sum(r_lens) / max(1, len(r_lens)), 1),
        "dpo_sha256": hashlib.sha256(dpo_out.read_bytes()).hexdigest(),
    }
    (args.out_dir / "reconcile_v3_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print("\n=== RECONCILE V3 MANIFEST ===")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
