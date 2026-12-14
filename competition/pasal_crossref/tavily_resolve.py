"""Tavily official `.go.id` last-mile citation resolver for PasalCrossRef (partner_tracks: [nebius]).

When PasalCrossRef-Nemotron extracts a valid, evidence-grounded external citation whose target
statute is not yet indexed in Pasal.id's static 228,681-work catalog (`reason="not_found"`),
this module resolves the citation live against official Indonesian government portals (`*.go.id`)
via Tavily Search API with deterministic (type, number, year) verification and full API receipt logging.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from eval_harness import load_jsonl  # noqa: E402
from pasal_replay import _CODE_TO_TYPE_TEXT, build_resolve_args  # noqa: E402
from schema import strip_json_fences  # noqa: E402
from scorer import check_evidence, norm_number, norm_type, norm_year  # noqa: E402

OFFICIAL_GO_ID_DOMAINS = ["go.id"]

_TYPE_TOKENS: dict[str, tuple[str, ...]] = {
    "UU": ("uu", "undang-undang", "undang undang"),
    "PERPPU": ("perppu", "perpu", "pengganti undang-undang"),
    "PP": ("pp", "peraturan pemerintah"),
    "PERPRES": ("perpres", "peraturan presiden"),
    "KEPPRES": ("keppres", "keputusan presiden"),
    "INPRES": ("inpres", "instruksi presiden"),
    "PERMEN": ("permen", "pmk", "peraturan menteri"),
    "KEPMEN": ("kepmen", "kmk", "keputusan menteri"),
    "PERBAN": ("perban", "peraturan badan", "peraturan lembaga", "peraturan kepala", "peraturan komisi", "perpol", "perja", "perka"),
    "PERDA": ("perda", "peraturan daerah"),
    "PERGUB": ("pergub", "peraturan gubernur"),
    "PERBUP": ("perbup", "peraturan bupati"),
    "PERWALI": ("perwali", "perwal", "peraturan wali kota", "peraturan walikota"),
    "QANUN": ("qanun",),
    "PERDAIS": ("perdais", "daerah istimewa"),
    "PERDASUS": ("perdasus", "daerah khusus"),
    "POJK": ("pojk", "otoritas jasa keuangan"),
    "PBI": ("pbi", "bank indonesia"),
    "PERMA": ("perma", "mahkamah agung"),
    "PKPU": ("pkpu", "komisi pemilihan umum"),
    "KEPKPU": ("kepkpu", "keputusan komisi pemilihan umum"),
    "SE": ("surat edaran", "se "),
}


def is_official_go_id(url: str) -> bool:
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
    except Exception:
        return False
    return host == "go.id" or host.endswith(".go.id")


def verify_hit_matches(hit: dict[str, Any], code: str, number: str, year: int, issuer: str | None = None) -> tuple[bool, str]:
    """Strict zero-false-positive official `.go.id` verifier.

    Checks ONLY the regulation's own title header (before 'tentang') and URL path slug so an
    amending statute mentioning an older law inside 'tentang Perubahan atas ...' is NEVER mistaken
    for the target regulation itself.
    """
    url = str(hit.get("url") or "")
    title = str(hit.get("title") or "")
    if not is_official_go_id(url):
        return False, "non_go_id_domain"

    # Restrict matching to the statute's own header (before 'tentang') + URL path slug
    title_head = re.split(r"\btentang\b", title.lower(), maxsplit=1)[0]
    url_path = urllib.parse.unquote(urllib.parse.urlparse(url).path).lower()
    hay_norm = re.sub(r"[^a-z0-9]+", " ", f"{title_head} {url_path}")

    # 1. Exact year token in own header or URL path
    if not re.search(rf"\b{year}\b", hay_norm):
        return False, "year_mismatch"

    # 2. Exact number token in own header or URL path
    # Extract leading numeric sequence (skipping prefixes like 'per-', 'kep-', 'hk.01.07/')
    digit_tokens = [t.lstrip("0") or "0" for t in re.findall(r"\d+", number) if t != str(year)]
    if not digit_tokens:
        return False, "empty_number"
    primary_num = digit_tokens[0]
    if not re.search(rf"\b0*{re.escape(primary_num)}\b", hay_norm):
        return False, "number_mismatch"
    # Guard against URL slugs explicitly naming a DIFFERENT primary regulation number (e.g. 'no-5-tahun-2025' or '2-pmk-02-2015')
    slug_num_m = re.search(r"(?:\bno[-_ ]+|/)0*(\d+)(?:[-_ ]+(?:tahun|pmk|pojk|pbi|mbu|per))", url_path)
    if slug_num_m:
        slug_num = slug_num_m.group(1).lstrip("0") or "0"
        if slug_num != primary_num:
            return False, f"url_slug_number_conflict:{slug_num}!={primary_num}"
    # Also verify distinctive alpha code (e.g. pmk, pojk, pbi, mbu) when present in compound numbers
    alpha_tokens = [t for t in re.findall(r"[a-z]+", number.lower()) if len(t) >= 3 and t not in ("per", "kep", "tahun", "nomor")]
    for atok in alpha_tokens[:1]:
        if atok not in hay_norm:
            return False, "compound_code_mismatch"

    # 3. Type token match in own header or URL path
    expected_toks = _TYPE_TOKENS.get(code, ())
    if expected_toks:
        if not any(tok in hay_norm for tok in expected_toks):
            return False, "type_mismatch"

    # 4. For regional statutes, if issuer_region is known, require at least one distinctive region word
    if code in ("PERDA", "PERGUB", "PERBUP", "PERWALI", "QANUN", "PERDAIS", "PERDASUS") and issuer:
        stop = {"provinsi", "kabupaten", "kota", "daerah", "istimewa", "khusus", "ibu", "peraturan", "gubernur", "bupati", "wali"}
        reg_words = [w for w in re.findall(r"[a-z]+", issuer.lower()) if w not in stop and len(w) >= 3]
        if reg_words:
            full_norm = re.sub(r"[^a-z0-9]+", " ", f"{title.lower()} {url.lower()}")
            if not any(w in full_norm for w in reg_words):
                return False, "region_mismatch"

    return True, "verified_go_id_header_exact"


def build_query(code: str, number: str, year: int, issuer: str | None) -> str:
    base = _CODE_TO_TYPE_TEXT.get(code, code)
    parts = [base]
    if issuer and code in ("PERMEN", "KEPMEN", "PERBAN", "PERDA", "PERGUB", "PERBUP", "PERWALI", "QANUN"):
        parts.append(str(issuer))
    parts.append(f"Nomor {number} Tahun {year}")
    return " ".join(parts)


def query_tavily_one(
    key: tuple[str, str, int, str | None],
    *,
    api_key: str,
    max_results: int = 5,
    max_retries: int = 4,
) -> dict[str, Any]:
    code, number, year, issuer = key
    query = build_query(code, number, year, issuer)
    payload = json.dumps({
        "api_key": api_key,
        "query": query,
        "search_depth": "basic",
        "max_results": max_results,
        "include_domains": OFFICIAL_GO_ID_DOMAINS,
    }).encode("utf-8")

    last_err: str | None = None
    for attempt in range(max_retries):
        t0 = time.time()
        try:
            req = urllib.request.Request(
                "https://api.tavily.com/search",
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "pasal-crossref-nemotron/1.0"},
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                status = resp.status
                data = json.loads(resp.read().decode("utf-8"))
            lat = time.time() - t0
            results = data.get("results") or []
            verified_hit = None
            reasons = []
            for h in results:
                ok, why = verify_hit_matches(h, code, number, year, issuer=issuer)
                reasons.append(why)
                if ok:
                    verified_hit = {
                        "url": h.get("url"),
                        "title": h.get("title"),
                        "domain": urllib.parse.urlparse(str(h.get("url") or "")).hostname,
                        "score": h.get("score"),
                        "verification": why,
                    }
                    break
            return {
                "instrument_type": code,
                "number": number,
                "year": year,
                "issuer_region": issuer,
                "query": query,
                "http_status": status,
                "latency_s": round(lat, 3),
                "credits_used": 1,
                "n_raw_results": len(results),
                "resolved": verified_hit is not None,
                "verified_hit": verified_hit,
                "rejection_reasons": reasons[:3] if verified_hit is None else [],
                "error": None,
            }
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (2**attempt))
                continue
            break
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(1.5 * (2**attempt))
    return {
        "instrument_type": code,
        "number": number,
        "year": year,
        "issuer_region": issuer,
        "query": query,
        "http_status": 0,
        "latency_s": 0.0,
        "credits_used": 0,
        "n_raw_results": 0,
        "resolved": False,
        "verified_hit": None,
        "rejection_reasons": [],
        "error": last_err,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--preds", type=Path, required=True)
    p.add_argument("--pasal-repo", type=Path, required=True)
    p.add_argument("--catalog-jsonl", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    api_key = os.environ.get("TAVILY_API_KEY", "").strip()
    assert api_key, "TAVILY_API_KEY environment variable is required"

    sys.path.insert(0, str(args.pasal_repo / "scripts"))
    sys.path.insert(0, str(args.pasal_repo / "scripts" / "ops" / "work_card"))
    from resolve import WorkIndex  # type: ignore

    rows = [json.loads(line) for line in args.catalog_jsonl.open("r", encoding="utf-8") if line.strip()]
    wi = WorkIndex(rows)
    gold = load_jsonl(args.gold)
    pred_rows = load_jsonl(args.preds)
    pmap = {
        r["id"]: r.get("raw_text", r.get("raw", ""))
        for r in pred_rows
        if int(r.get("seed", args.seed)) == args.seed and r.get("kind", "legal") == "legal"
    }

    unresolved_keys: dict[tuple[str, str, int, str | None], int] = {}
    total_ext_grounded = 0
    total_catalog_resolved = 0
    total_not_found = 0

    for item in gold:
        parsed, _, _ = strip_json_fences(pmap.get(item["id"], ""))
        if not parsed:
            continue
        for r in parsed.get("references") or []:
            if not isinstance(r, dict) or r.get("target_kind") != "external":
                continue
            if check_evidence(r, item["text"], current_pasal=item.get("current_pasal"), section=item.get("section")):
                continue
            total_ext_grounded += 1
            tt, num, yr, iss = build_resolve_args(r)
            res = wi.resolve(
                type_text=tt,
                number=num,
                year=yr,
                issuer_region=iss,
                source_work_id=item["work"]["id"],
                quote=r.get("evidence"),
                operative=r.get("relation") in ("mengubah", "mencabut", "menyatakan_tidak_berlaku"),
            )
            if res.status == "resolved":
                total_catalog_resolved += 1
            elif res.reason == "not_found":
                total_not_found += 1
                code = norm_type(r.get("instrument_type"))
                if code and num and yr:
                    k = (code, num, int(yr), iss)
                    unresolved_keys[k] = unresolved_keys.get(k, 0) + 1

    unique_keys = sorted(unresolved_keys.keys())
    print(
        f"[tavily] grounded_ext={total_ext_grounded} catalog_resolved={total_catalog_resolved} "
        f"not_found_mentions={total_not_found} unique_not_found_statutes={len(unique_keys)}",
        flush=True,
    )

    t0 = time.time()
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(query_tavily_one, k, api_key=api_key) for k in unique_keys]
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            k = (rec["instrument_type"], rec["number"], rec["year"], rec["issuer_region"])
            rec["mention_count"] = unresolved_keys[k]
            records.append(rec)

    records.sort(key=lambda r: (-int(r["resolved"]), -r["mention_count"], r["instrument_type"], r["year"]))
    n_res_unique = sum(1 for r in records if r["resolved"])
    n_res_mentions = sum(r["mention_count"] for r in records if r["resolved"])
    lats = [r["latency_s"] for r in records if r["latency_s"] > 0]
    credits = sum(int(r["credits_used"]) for r in records)

    receipt = {
        "provider": "Tavily Search API (official *.go.id allowlist)",
        "seed": args.seed,
        "catalog_works_indexed": len(wi.by_id),
        "total_grounded_external_mentions": total_ext_grounded,
        "catalog_resolved_mentions": total_catalog_resolved,
        "catalog_not_found_mentions": total_not_found,
        "unique_not_found_statutes_queried": len(unique_keys),
        "tavily_verified_go_id_unique_statutes": n_res_unique,
        "tavily_verified_go_id_mentions": n_res_mentions,
        "unique_recovery_rate_pct": round(100.0 * n_res_unique / len(unique_keys), 2) if unique_keys else 0.0,
        "mention_recovery_rate_pct": round(100.0 * n_res_mentions / total_not_found, 2) if total_not_found else 0.0,
        "combined_resolved_mentions": total_catalog_resolved + n_res_mentions,
        "total_api_calls": len(records),
        "http_200_count": sum(1 for r in records if r["http_status"] == 200),
        "error_count": sum(1 for r in records if r.get("error")),
        "total_tavily_credits_used": credits,
        "wall_seconds": round(time.time() - t0, 2),
        "latency_p50_s": round(statistics.median(lats), 3) if lats else None,
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[tavily] Resolved {n_res_unique}/{len(unique_keys)} unique statutes "
        f"({n_res_mentions}/{total_not_found} mentions, {receipt['mention_recovery_rate_pct']:.1f}%) "
        f"using {credits} Tavily credits in {receipt['wall_seconds']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
