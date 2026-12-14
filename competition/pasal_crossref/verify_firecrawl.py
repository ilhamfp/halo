"""Verify official public provenance of held-out 2026 Indonesian regulations via Firecrawl v2.

Scrapes each regulation's official government / BPK / JDIH `source_url` via Firecrawl
`/v2/scrape`. When an upstream portal (e.g. peraturan.go.id) fails or blocks proxy
tunnels, automatically falls back to a paced Firecrawl `/v2/search` lookup on
`peraturan.bpk.go.id` to verify the exact regulation number, year, and official PDF mirror.

Zero hardcoded developer paths: reads `FIRECRAWL_API_KEY` from the environment (or an
optional `--env` file) and logs exact Firecrawl error codes cleanly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def load_firecrawl_key(env_path: Path | None = None) -> str:
    if os.environ.get("FIRECRAWL_API_KEY"):
        return os.environ["FIRECRAWL_API_KEY"].strip()
    if env_path and env_path.exists():
        for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip().removeprefix("export ").strip()
            if s.startswith("FIRECRAWL_API_KEY="):
                val = s.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError("FIRECRAWL_API_KEY not set in environment (or pass --env)")


def _fc_post(endpoint: str, payload: dict[str, Any], api_key: str, *, timeout: int = 45) -> dict[str, Any]:
    req = Request(
        f"https://api.firecrawl.dev{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "PasalCrossRefVerifier/2.0",
        },
        method="POST",
    )
    for attempt in range(4):
        try:
            with urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except HTTPError as err:
            raw_body = err.read().decode("utf-8", errors="ignore")[:240]
            code_tag = f"HTTP {err.code}"
            try:
                j = json.loads(raw_body)
                if j.get("code"):
                    code_tag = f"HTTP {err.code}:{j['code']}"
            except Exception:
                pass
            if err.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(2.5 * (attempt + 1))
                continue
            return {"success": False, "error": code_tag, "error_detail": raw_body[:160]}
        except (URLError, TimeoutError) as err:
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
                continue
            return {"success": False, "error": f"net:{type(err).__name__}", "error_detail": str(err)[:160]}
    return {"success": False, "error": "retries_exhausted"}


_TYPE_FULL_NAME = {
    "UU": "Undang-Undang",
    "PERPPU": "Peraturan Pemerintah Pengganti Undang-Undang",
    "PP": "Peraturan Pemerintah",
    "PERPRES": "Peraturan Presiden",
    "KEPPRES": "Keputusan Presiden",
    "INPRES": "Instruksi Presiden",
    "PERMEN": "Peraturan Menteri",
    "KEPMEN": "Keputusan Menteri",
    "PERBAN": "Peraturan Badan",
    "PERDA": "Peraturan Daerah",
    "PERGUB": "Peraturan Gubernur",
    "PERBUP": "Peraturan Bupati",
    "PERWALI": "Peraturan Wali Kota",
    "POJK": "Peraturan Otoritas Jasa Keuangan",
    "PBI": "Peraturan Bank Indonesia",
    "PERMA": "Peraturan Mahkamah Agung",
    "QANUN": "Qanun",
}


def verify_work(work: dict[str, Any], api_key: str, *, allow_bpk_fallback: bool = True) -> dict[str, Any]:
    url = work.get("source_url") or ""
    if not url.startswith("http"):
        return {"work_id": work["id"], "url": url, "verified": False, "reason": "missing_url"}
    resp = _fc_post(
        "/v2/scrape",
        {"url": url, "formats": ["markdown"], "onlyMainContent": True, "maxAge": 86400000},
        api_key,
    )
    num = str(work.get("number") or "").strip().lower()
    yr = str(work.get("year") or "").strip()

    def _check_blob(blob: str, status_code: int | None) -> tuple[bool, bool, bool]:
        bl = blob.lower()
        nh = bool(num and re.search(rf"(?<![0-9a-z])0*{re.escape(num)}(?![0-9a-z])", bl))
        yh = bool(yr and yr in bl)
        pf = ".pdf" in bl or "download" in bl
        ok = bool(nh and yh and (status_code in (None, 200)))
        return ok, pf, (nh and yh)

    if resp.get("success"):
        data = resp.get("data") or {}
        md = data.get("markdown") or ""
        meta = data.get("metadata") or {}
        sc = meta.get("statusCode")
        ok, pf, _ = _check_blob(md + "\n" + str(meta.get("title") or ""), sc)
        if ok:
            return {
                "work_id": work["id"],
                "frbr_uri": work.get("frbr_uri"),
                "type_code": work.get("type_code"),
                "number": work.get("number"),
                "year": work.get("year"),
                "url": url,
                "http_status": sc,
                "verified": True,
                "verified_via": "direct_scrape",
                "pdf_link_seen": pf,
                "page_title": str(meta.get("title") or "")[:160],
                "markdown_sha256": hashlib.sha256(md.encode("utf-8")).hexdigest()[:16],
                "markdown_chars": len(md),
            }
        err_reason = f"content_mismatch_http_{sc}"
    else:
        err_reason = resp.get("error", "scrape_failed")

    # Paced Firecrawl /v2/search BPK official mirror fallback (e.g., when peraturan.go.id blocks tunnels)
    if allow_bpk_fallback and num and yr:
        tname = _TYPE_FULL_NAME.get(str(work.get("type_code") or "").upper(), "")
        q = f'site:peraturan.bpk.go.id "{tname} Nomor {work.get("number")} Tahun {yr}"' if tname else f'site:peraturan.bpk.go.id "Nomor {work.get("number")} Tahun {yr}"'
        time.sleep(1.0)
        sresp = _fc_post("/v2/search", {"query": q, "limit": 5}, api_key)
        if sresp.get("success"):
            sdata = sresp.get("data") or {}
            web = sdata.get("web", []) if isinstance(sdata, dict) else (sdata if isinstance(sdata, list) else [])
            for hit in web:
                hu = hit.get("url") or ""
                blob = f"{hit.get('title', '')} {hit.get('description', '')} {hu}"
                ok, pf, _ = _check_blob(blob, 200)
                if ok and "peraturan.bpk.go.id" in hu:
                    return {
                        "work_id": work["id"],
                        "frbr_uri": work.get("frbr_uri"),
                        "type_code": work.get("type_code"),
                        "number": work.get("number"),
                        "year": work.get("year"),
                        "url": url,
                        "mirror_url": hu,
                        "verified": True,
                        "verified_via": "bpk_search_mirror",
                        "direct_error": err_reason,
                        "pdf_link_seen": pf,
                        "page_title": str(hit.get("title") or "")[:160],
                    }

    return {
        "work_id": work["id"],
        "frbr_uri": work.get("frbr_uri"),
        "type_code": work.get("type_code"),
        "number": work.get("number"),
        "year": work.get("year"),
        "url": url,
        "verified": False,
        "reason": err_reason,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True, help="JSONL split file with work dicts")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--env", type=Path, default=None, help="Optional .env file containing FIRECRAWL_API_KEY")
    parser.add_argument("--max-works", type=int, default=400)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    api_key = load_firecrawl_key(args.env)
    seen: dict[int, dict[str, Any]] = {}
    for line in args.input.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        w = row["work"]
        if w["id"] not in seen:
            seen[w["id"]] = w
    works = list(seen.values())[: args.max_works]
    print(f"Verifying {len(works)} distinct regulations via Firecrawl v2 (workers={args.workers})...", flush=True)

    results: list[dict[str, Any]] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(verify_work, w, api_key): w for w in works}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            results.append(res)
            if i % 25 == 0 or i == len(works):
                ok = sum(r["verified"] for r in results)
                print(f"  [{i}/{len(works)}] verified={ok} elapsed={time.time()-t0:.1f}s", flush=True)

    results.sort(key=lambda r: r["work_id"])
    summary = {
        "total_works": len(results),
        "verified": sum(r["verified"] for r in results),
        "verified_direct": sum(r.get("verified_via") == "direct_scrape" for r in results),
        "verified_bpk_mirror": sum(r.get("verified_via") == "bpk_search_mirror" for r in results),
        "pdf_link_seen": sum(r.get("pdf_link_seen", False) for r in results),
        "failure_reasons": dict(Counter(r.get("reason") for r in results if not r["verified"]).most_common(15)),
        "hosts": dict(Counter(re.sub(r"^https?://([^/]+).*", r"\1", r["url"]) for r in results).most_common(10)),
        "elapsed_s": round(time.time() - t0, 1),
        "records": results,
    }
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("DONE:", {k: v for k, v in summary.items() if k != "records"})


if __name__ == "__main__":
    main()
