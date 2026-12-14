"""Build a 100% Zero-DB Live Firecrawl 2026 Indonesian Regulation Benchmark Split.

Uses Firecrawl v2 (`/v2/search` + `/v2/scrape` with native `parsers: ["pdf"]`)
directly against live official Indonesian government portals (`peraturan.bpk.go.id`
and regional JDIH sites) to discover and parse brand-new 2026 regulations, segment
their legislative text (`Mengingat`, `pasal_perubahan`, `ketentuan_penutup`,
`batang_tubuh`), exclude any work/family already present in the Pasal.id corpus splits,
and emit a clean, verifiable fresh-2026 evaluation pool + Firecrawl usage receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from build_corpus_v3 import (
    clean_family_title,
    clean_pdf_noise,
    has_severe_ocr_or_truncation,
    is_amending_work,
    tag_phenomena,
    text_norm_hash,
)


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
    raise RuntimeError("Set FIRECRAWL_API_KEY environment variable or pass --env")


def fc_post(endpoint: str, payload: dict[str, Any], api_key: str, *, timeout: int = 60) -> dict[str, Any]:
    req = Request(
        f"https://api.firecrawl.dev{endpoint}",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "PasalCrossRefLive2026/2.0",
        },
        method="POST",
    )
    for attempt in range(4):
        try:
            with urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except HTTPError as err:
            body = err.read().decode("utf-8", errors="ignore")[:240]
            if err.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(3.0 * (attempt + 1))
                continue
            return {"success": False, "error": f"HTTP {err.code}: {body}"}
        except (URLError, TimeoutError) as err:
            if attempt < 3:
                time.sleep(2.5 * (attempt + 1))
                continue
            return {"success": False, "error": str(err)[:180]}
    return {"success": False, "error": "retries_exhausted"}


_TYPE_URL_MAP = [
    ("uu-no-", "UU"),
    ("pp-no-", "PP"),
    ("perpres-no-", "PERPRES"),
    ("keppres-no-", "KEPPRES"),
    ("inpres-no-", "INPRES"),
    ("permen", "PERMEN"),
    ("pmk-no-", "PERMEN"),
    ("perban-", "PERBAN"),
    ("perka-", "PERBAN"),
    ("peraturan-", "PERBAN"),
    ("pojk-no-", "POJK"),
    ("pbi-no-", "PBI"),
    ("perda-", "PERDA"),
    ("pergub-", "PERGUB"),
    ("perbup-", "PERBUP"),
    ("perwali-", "PERWALI"),
    ("perwal-", "PERWALI"),
    ("qanun-", "QANUN"),
]


def infer_work_meta(url: str, page_title: str, md: str) -> dict[str, Any] | None:
    ul = url.lower()
    slug = ul.rstrip("/").split("/")[-1]
    tcode = "OTHER"
    for pref, code in _TYPE_URL_MAP:
        if slug.startswith(pref):
            tcode = code
            break
    if tcode == "OTHER":
        for pref, code in _TYPE_URL_MAP:
            if pref in slug:
                tcode = code
                break
    # Extract Nomor and Tahun 2026 from pre-preamble title block or URL slug (never Mengingat)
    head = md[:1800]
    title_block = re.split(r"\b(?:Menimbang|Mengingat)\b", head, maxsplit=1, flags=re.I)[0]
    m = re.search(r"NOMOR\s+([0-9][0-9A-Za-z./-]*)\s+TAHUN\s+(2026)\b", title_block, re.I)
    if not m:
        m = re.search(r"no[-.\s]+([0-9][0-9a-z]*)[-\s]+tahun[-\s]+(2026)", slug, re.I)
    if not m:
        return None
    num, yr = m.group(1), int(m.group(2))
    # Only infer type_code from pre-preamble title_block when URL slug did not classify it
    if tcode == "OTHER":
        hl = title_block.lower()
        if "undang-undang nomor" in hl or "undang-undang republik indonesia" in hl:
            tcode = "UU"
        elif "peraturan pemerintah nomor" in hl or "peraturan pemerintah republik indonesia" in hl:
            tcode = "PP"
        elif "peraturan presiden" in hl:
            tcode = "PERPRES"
        elif "keputusan presiden" in hl:
            tcode = "KEPPRES"
        elif "peraturan menteri" in hl:
            tcode = "PERMEN"
        elif "peraturan otoritas jasa keuangan" in hl:
            tcode = "POJK"
        elif "peraturan bank indonesia" in hl:
            tcode = "PBI"
        elif "peraturan gubernur" in hl:
            tcode = "PERGUB"
        elif "peraturan bupati" in hl:
            tcode = "PERBUP"
        elif "peraturan wali kota" in hl or "peraturan walikota" in hl:
            tcode = "PERWALI"
        elif "peraturan daerah" in hl:
            tcode = "PERDA"
        elif re.search(r"peraturan\s+(?:badan|lembaga|komisi|kepala)", hl):
            tcode = "PERBAN"

    # Extract title
    tm = re.search(r"TENTANG\s*\n+\s*#?\s*([^\n]{10,240})", title_block, re.I)
    subj = re.sub(r"[#*`]+", "", tm.group(1)).strip() if tm else page_title
    title_id = f"{tcode} Nomor {num} Tahun {yr} tentang {subj}"[:260]
    wid = int(hashlib.sha256(url.encode("utf-8")).hexdigest()[:8], 16)
    return {
        "id": wid,
        "frbr_uri": f"/akn/id/act/{tcode.lower()}/{yr}/{num.lower()}",
        "type_code": tcode,
        "number": num,
        "year": yr,
        "title_id": title_id,
        "source_url": url,
        "locality_key": None,
    }


def segment_markdown_to_units(work: dict[str, Any], md: str) -> list[dict[str, Any]]:
    """Segment Firecrawl native-PDF markdown into Mengingat, intact Pasal I, Penutup, and Batang Tubuh."""
    # Strip markdown heading symbols cleanly while keeping line breaks
    plain = re.sub(r"^#+\s*", "", md, flags=re.M)
    plain = clean_pdf_noise(plain)
    units: list[dict[str, Any]] = []
    amending = is_amending_work(work["title_id"])

    # 1. Mengingat
    m_meng = re.search(r"\bMengingat\s*:", plain, re.I)
    if m_meng:
        tail = plain[m_meng.start() :]
        m_end = re.search(r"\bMEMUTUSKAN\b|\bMENETAPKAN\b", tail, re.I)
        if m_end:
            meng = tail[: m_end.start()].strip()
            if 120 <= len(meng) <= 2600 and not has_severe_ocr_or_truncation(meng):
                units.append({
                    "work": work,
                    "section": "mengingat",
                    "current_pasal": None,
                    "text": meng,
                })

    # 2. Split body starting after Menetapkan / MEMUTUSKAN
    body_start = 0
    m_mem = re.search(r"\bMEMUTUSKAN\b", plain, re.I)
    if m_mem:
        body_start = m_mem.start()
    body = plain[body_start:]
    # Stop before "Agar setiap orang mengetahuinya" / Penjelasan / Lampiran
    m_stop = re.search(r"\bAgar\s+setiap\s+orang\s+mengetahuinya\b|\nPENJELASAN\b|\nLAMPIRAN\b", body, re.I)
    if m_stop:
        body = body[: m_stop.start()]

    # Find top-level Pasal headings
    if amending:
        # For amending statutes, split ONLY on Roman Pasal I / Pasal II so quoted amended articles stay intact inside Pasal I!
        pat = re.compile(r"(?m)^Pasal\s+(I|II|III)\s*$")
    else:
        pat = re.compile(r"(?m)^Pasal\s+(\d+[A-Za-z]?)\s*$")

    matches = list(pat.finditer(body))
    for i, m in enumerate(matches):
        pnum = m.group(1).strip()
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        chunk = body[start:end].strip()
        # Strip leading "Pasal X" line into clean body text
        chunk = re.sub(rf"^Pasal\s+{re.escape(pnum)}\s*\n+", "", chunk, flags=re.I).strip()
        is_pp = bool(pnum.upper() == "I" and re.search(r"\b(?:diubah|mengubah|disisipkan|dihapus)\b", chunk, re.I))
        max_len = 3200 if is_pp else 2400
        if not (70 <= len(chunk) <= max_len) or has_severe_ocr_or_truncation(chunk):
            continue
        if is_pp:
            sec = "pasal_perubahan"
        elif pnum.upper() == "II" or re.search(
            r"(?:Peraturan|Undang[- ]Undang|Keputusan|Qanun|Ketentuan)[^.;\n]{0,160}\b(?:dicabut|dinyatakan\s+tidak\s+berlaku|tidak\s+berlaku|tetap\s+berlaku)\b"
            r"|\bmulai\s+berlaku\s+pada\s+tanggal\b",
            chunk,
            re.I,
        ):
            sec = "ketentuan_penutup"
        else:
            sec = "batang_tubuh"
        units.append({
            "work": work,
            "section": sec,
            "current_pasal": pnum,
            "text": chunk,
        })
    return units


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=Path, default=Path.home() / "dev/pasal-id-2/pasal-id/scripts/.env")
    parser.add_argument("--exclude-corpus-dir", type=Path, required=True, help="Directory with train/dev/test/reserve_raw.jsonl to keep 100% disjoint")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-laws", type=int, default=35)
    parser.add_argument("--target-units", type=int, default=100)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    api_key = load_firecrawl_key(args.env)

    # Load all existing families, (type,num,year) keys, and URLs to guarantee ZERO overlap with Pasal.id splits!
    blocked_fams: set[str] = set()
    blocked_triples: set[tuple[str, str, int]] = set()
    blocked_hashes: set[str] = set()
    for sp in ("train_raw.jsonl", "dev_raw.jsonl", "test_raw.jsonl", "reserve_raw.jsonl"):
        p = args.exclude_corpus_dir / sp
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            blocked_fams.add(r["family_id"])
            blocked_hashes.add(r["text_hash"])
            w = r["work"]
            blocked_triples.add((str(w.get("type_code", "")).upper(), str(w.get("number", "")).lower(), int(w.get("year") or 0)))

    # 1. Discover fresh 2026 official Indonesian legislation pages/PDFs via Firecrawl /v2/search
    queries = [
        'site:peraturan.bpk.go.id/Details "Tahun 2026" "Undang-Undang Nomor"',
        'site:peraturan.bpk.go.id/Details "Tahun 2026" "Peraturan Pemerintah Nomor"',
        'site:peraturan.bpk.go.id/Details "Tahun 2026" "Peraturan Presiden Nomor"',
        'site:peraturan.bpk.go.id/Details "Tahun 2026" "Peraturan Menteri"',
        'site:peraturan.bpk.go.id/Details "Tahun 2026" "Peraturan Daerah"',
        'site:peraturan.bpk.go.id/Details "Tahun 2026" "Peraturan Gubernur"',
        'site:peraturan.bpk.go.id/Details "Tahun 2026" "Peraturan Bupati"',
        'site:peraturan.bpk.go.id/Details "Tahun 2026" "Perubahan atas"',
        'site:peraturan.bpk.go.id/Details "Tahun 2026" "Peraturan Badan"',
        'site:peraturan.bpk.go.id/Details "Tahun 2026" "Keputusan Presiden"',
        'site:peraturan.bpk.go.id/Download "Tahun 2026" filetype:pdf',
        'site:peraturan.bpk.go.id/Details "Tahun 2026" "Peraturan Wali Kota"',
    ]

    candidate_pages: list[tuple[str, str]] = []
    seen_urls: set[str] = set()
    credits_est = 0
    for q in queries:
        resp = fc_post("/v2/search", {"query": q, "limit": 12}, api_key)
        credits_est += 2
        data = resp.get("data") or {}
        web = data.get("web", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
        for hit in web:
            u = hit.get("url") or ""
            if u and u not in seen_urls and ("peraturan.bpk.go.id/Details/" in u or "peraturan.bpk.go.id/Download/" in u):
                seen_urls.add(u)
                candidate_pages.append((u, hit.get("title") or ""))
        time.sleep(1.2)
    print(f"Firecrawl /v2/search discovered {len(candidate_pages)} candidate 2026 BPK URLs", flush=True)

    # 2. Scrape Details pages to find official PDF links, then parse PDFs natively via Firecrawl parsers=["pdf"]!
    live_units: list[dict[str, Any]] = []
    law_receipts: list[dict[str, Any]] = []
    used_fams: set[str] = set()
    used_triples: set[tuple[str, str, int]] = set()
    laws_done = 0

    for url, page_title in candidate_pages:
        if laws_done >= args.target_laws and len(live_units) >= args.target_units:
            break
        pdf_url = None
        detail_url = url
        if "/Download/" in url and url.lower().endswith(".pdf"):
            pdf_url = url
        else:
            resp = fc_post("/v2/scrape", {"url": url, "formats": ["markdown", "links"], "onlyMainContent": False}, api_key)
            credits_est += 1
            if not resp.get("success"):
                law_receipts.append({"url": url, "status": "detail_failed", "error": resp.get("error")})
                continue
            d = resp.get("data") or {}
            links = d.get("links") or []
            md_detail = d.get("markdown") or ""
            # Find official BPK /Download/...pdf link
            for lk in links:
                if isinstance(lk, str) and "/Download/" in lk and lk.lower().endswith(".pdf"):
                    pdf_url = lk
                    break
            if not pdf_url:
                m_pdf = re.search(r"https?://peraturan\.bpk\.go\.id/Download/[^\s)\"']+\.pdf", md_detail, re.I)
                if m_pdf:
                    pdf_url = m_pdf.group(0)
            if not pdf_url:
                law_receipts.append({"url": url, "status": "no_pdf_link"})
                continue
            time.sleep(0.8)

        # Native Firecrawl v2 PDF scrape!
        pdf_resp = fc_post("/v2/scrape", {"url": pdf_url, "formats": ["markdown"], "parsers": ["pdf"]}, api_key, timeout=90)
        credits_est += 1
        if not pdf_resp.get("success"):
            law_receipts.append({"url": detail_url, "pdf_url": pdf_url, "status": "pdf_failed", "error": pdf_resp.get("error")})
            continue
        pdf_md = (pdf_resp.get("data") or {}).get("markdown") or ""
        if len(pdf_md) < 400:
            law_receipts.append({"url": detail_url, "pdf_url": pdf_url, "status": "pdf_too_short", "chars": len(pdf_md)})
            continue

        work = infer_work_meta(detail_url, page_title, pdf_md)
        if not work or work["year"] != 2026:
            law_receipts.append({"url": detail_url, "pdf_url": pdf_url, "status": "not_2026_or_unparsed_meta"})
            continue
        work["source_pdf_url"] = pdf_url
        triple = (work["type_code"], str(work["number"]).lower(), work["year"])
        fam = clean_family_title(work["title_id"], work.get("locality_key"))
        if triple in blocked_triples or triple in used_triples or fam in blocked_fams or fam in used_fams:
            law_receipts.append({"url": detail_url, "pdf_url": pdf_url, "status": "skipped_already_in_corpus", "triple": list(triple)})
            continue

        segs = segment_markdown_to_units(work, pdf_md)
        if not segs:
            law_receipts.append({"url": detail_url, "pdf_url": pdf_url, "status": "no_clean_units"})
            continue

        # Select up to 4 diverse units per law (prioritizing Mengingat, Pasal I, Penutup, then substantive body)
        special = [s for s in segs if s["section"] != "batang_tubuh"]
        body = [s for s in segs if s["section"] == "batang_tubuh"]
        chosen = special[:3] + body[: max(1, 4 - min(3, len(special)))]
        added_this_law = 0
        for u in chosen:
            h = text_norm_hash(u["text"])
            if h in blocked_hashes:
                continue
            u["family_id"] = fam
            u["text_hash"] = h
            u["tags"] = tag_phenomena(u)
            u["stratum"] = f"firecrawl_live:{u['section']}"
            live_units.append(u)
            blocked_hashes.add(h)
            added_this_law += 1

        if added_this_law > 0:
            laws_done += 1
            used_fams.add(fam)
            used_triples.add(triple)
            law_receipts.append({
                "url": detail_url,
                "pdf_url": pdf_url,
                "status": "ok",
                "type_code": work["type_code"],
                "number": work["number"],
                "year": work["year"],
                "title_id": work["title_id"],
                "markdown_chars": len(pdf_md),
                "markdown_sha256": hashlib.sha256(pdf_md.encode("utf-8")).hexdigest()[:16],
                "units_extracted": added_this_law,
            })
            print(f"  [Law {laws_done}] {work['type_code']} {work['number']}/2026 -> {added_this_law} units (total={len(live_units)})", flush=True)
        time.sleep(0.8)

    for idx, u in enumerate(live_units, 1):
        u["id"] = f"fclive26-{idx:04d}"

    out_jsonl = args.out_dir / "firecrawl_live_2026_raw.jsonl"
    out_jsonl.write_text("\n".join(json.dumps(u, ensure_ascii=False) for u in live_units) + "\n", encoding="utf-8")
    receipt = {
        "source": "Firecrawl v2 /v2/search + /v2/scrape (native parsers=['pdf']) on peraturan.bpk.go.id — ZERO Pasal.id DB overlap",
        "laws_harvested": laws_done,
        "units_extracted": len(live_units),
        "sections": dict(Counter(u["section"] for u in live_units)),
        "types": dict(Counter(u["work"]["type_code"] for u in live_units)),
        "tags": dict(Counter(t for u in live_units for t in u["tags"])),
        "estimated_firecrawl_credits": credits_est,
        "sha256": hashlib.sha256(out_jsonl.read_bytes()).hexdigest(),
        "laws": law_receipts,
    }
    (args.out_dir / "firecrawl_live_2026_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(f"\nDONE Firecrawl Live 2026: {laws_done} laws, {len(live_units)} units, ~{credits_est} credits")


if __name__ == "__main__":
    main()
