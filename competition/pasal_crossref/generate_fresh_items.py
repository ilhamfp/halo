"""Fresh-law benchmark item generator for PasalCrossRef (judge-reproducible).

Allows judges or Pasal.id engineers to generate brand-new evaluation items from ANY
public Indonesian regulation:
  1. From a public JDIH / peraturan.bpk.go.id / peraturan.go.id URL (using Firecrawl v2
     when FIRECRAWL_API_KEY is set, or standard HTTP + pdftotext fallback with zero keys)
  2. From a local official PDF or plain-text regulation file

Segments Mengingat, Pasal I (amendment), Batang Tubuh Pasal, and Ketentuan Penutup units
into the exact PasalCrossRef prompt contract so judges can test the model on brand-new laws
enacted after the competition cutoff.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from schema import SYSTEM_PROMPT, format_user_prompt


def fetch_markdown_firecrawl(url: str, api_key: str) -> tuple[str, dict[str, Any]]:
    payload = json.dumps({"url": url, "formats": ["markdown", "links"], "onlyMainContent": False}).encode("utf-8")
    req = Request(
        "https://api.firecrawl.dev/v2/scrape",
        data=payload,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=60) as r:
        resp = json.loads(r.read().decode("utf-8"))
    if not resp.get("success"):
        raise RuntimeError(f"Firecrawl scrape failed: {resp}")
    data = resp.get("data") or {}
    md = data.get("markdown") or ""
    meta = data.get("metadata") or {}
    links = data.get("links") or []
    # If this is an official JDIH/BPK portal landing page linking to the regulation PDF, follow the PDF link!
    if "Pasal 1" not in md and "Mengingat" not in md:
        pdf_urls = [u for u in links if isinstance(u, str) and (u.lower().endswith(".pdf") or "/download/" in u.lower())]
        if not pdf_urls:
            pdf_urls = re.findall(r"https?://[^\s)\"'>]+(?:\.pdf|/Download/[^\s)\"'>]+)", md, flags=re.I)
        for pu in pdf_urls[:3]:
            try:
                req_pdf = Request(pu, headers={"User-Agent": "Mozilla/5.0 PasalCrossRefGenerator/1.0"})
                with urlopen(req_pdf, timeout=45) as pr:
                    body = pr.read()
                if body[:5] == b"%PDF-":
                    with tempfile.NamedTemporaryFile(suffix=".pdf") as tf:
                        tf.write(body)
                        tf.flush()
                        pdf_txt = extract_text_from_pdf(Path(tf.name))
                    if len(pdf_txt) > 300:
                        meta["resolved_pdf_url"] = pu
                        return pdf_txt, meta
            except Exception:
                continue
    return md, meta


def extract_text_from_pdf(pdf_path: Path) -> str:
    if not shutil.which("pdftotext"):
        raise RuntimeError("Install Poppler pdftotext to extract text from PDFs")
    proc = subprocess.run(["pdftotext", str(pdf_path), "-"], capture_output=True, text=True, check=True)
    return proc.stdout


def segment_regulation_text(
    raw_text: str,
    *,
    work_meta: dict[str, Any],
    max_chars: int = 2200,
) -> list[dict[str, Any]]:
    """Segment raw Indonesian statutory text into Mengingat and Pasal-level units."""
    text = re.sub(r"\r\n?", "\n", raw_text)
    units: list[dict[str, Any]] = []

    # 1. Mengingat block
    m_meng = re.search(r"\bMengingat\s*:\s*(.+?)(?:\bMEMUTUSKAN\b|\bMenetapkan\s*:)", text, flags=re.I | re.S)
    if m_meng:
        meng = re.sub(r"\s+", " ", m_meng.group(0)).strip()
        meng = re.sub(r"\s*(?:MEMUTUSKAN|Menetapkan\s*:).*$", "", meng, flags=re.I).strip()
        if 120 <= len(meng) <= max_chars:
            units.append({
                "section": "mengingat",
                "current_pasal": None,
                "text": meng,
            })

    # 2. Body Pasal blocks (cut before PENJELASAN or LAMPIRAN)
    body = re.split(r"\n\s*(?:PENJELASAN\s+ATAS|LAMPIRAN\b)", text, maxsplit=1, flags=re.I)[0]
    pasal_iter = list(re.finditer(r"(?:^|\n)\s*Pasal\s+(\d+[A-Za-z]?|I{1,3}|IV|V)\s*(?:\n|$)", body))
    in_closing = False
    for idx, pm in enumerate(pasal_iter):
        start = pm.start()
        end = pasal_iter[idx + 1].start() if idx + 1 < len(pasal_iter) else len(body)
        # Check if KETENTUAN PENUTUP appeared before this Pasal
        prefix = body[max(0, start - 200) : start]
        if re.search(r"KETENTUAN\s+PENUTUP|KETENTUAN\s+PERALIHAN", prefix, re.I):
            in_closing = True
        chunk = body[pm.end() : end]
        # Strip trailing Ditetapkan/Diundangkan signature block from last Pasal
        chunk = re.split(r"\n\s*(?:Ditetapkan\s+di|Agar\s+setiap\s+orang\s+mengetahuinya)", chunk, maxsplit=1, flags=re.I)[0]
        pnum = pm.group(1).strip()
        clean = re.sub(r"\s+", " ", chunk).strip()
        if not (70 <= len(clean) <= max_chars):
            continue
        if pnum.upper() == "I" and re.search(r"\b(?:diubah|mengubah|disisipkan|dihapus)\b", clean, re.I):
            sec = "pasal_perubahan"
        elif in_closing or re.search(r"\bdicabut\b|\bdinyatakan\s+tidak\s+berlaku\b|\bmulai\s+berlaku\b", clean, re.I):
            sec = "ketentuan_penutup"
        else:
            sec = "batang_tubuh"
        units.append({
            "section": sec,
            "current_pasal": pnum,
            "text": clean,
        })

    out: list[dict[str, Any]] = []
    for i, u in enumerate(units):
        uid = hashlib.sha256(f"{work_meta.get('frbr_uri','')}|{u['section']}|{u['current_pasal']}|{u['text']}".encode()).hexdigest()[:12]
        item = {
            "id": f"fresh-{uid}-{i:03d}",
            "family_id": f"fresh-{work_meta.get('type_code','REG')}-{work_meta.get('year','')}-{work_meta.get('number','')}",
            "work": work_meta,
            "section": u["section"],
            "current_pasal": u["current_pasal"],
            "text": u["text"],
        }
        item["messages"] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_user_prompt(item)},
        ]
        out.append(item)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--pdf", type=Path, help="Local official regulation PDF")
    src.add_argument("--text-file", type=Path, help="Local plain-text regulation file")
    src.add_argument("--url", help="Official government regulation URL (uses Firecrawl if FIRECRAWL_API_KEY is set)")
    p.add_argument("--type-code", required=True, help="e.g. UU, PP, PERPRES, PERMEN, PERDA, PERBUP")
    p.add_argument("--number", required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--title", required=True)
    p.add_argument("--issuer-region", default="Nasional")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    meta_extra: dict[str, Any] = {}
    if args.pdf:
        raw_text = extract_text_from_pdf(args.pdf)
        source_url = str(args.pdf)
    elif args.text_file:
        raw_text = args.text_file.read_text(encoding="utf-8")
        source_url = str(args.text_file)
    else:
        source_url = args.url
        fc_key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
        if fc_key:
            raw_text, meta_extra = fetch_markdown_firecrawl(args.url, fc_key)
        else:
            with urlopen(Request(args.url, headers={"User-Agent": "PasalCrossRefGenerator/1.0"}), timeout=30) as r:
                body = r.read()
            if body[:5] == b"%PDF-":
                with tempfile.NamedTemporaryFile(suffix=".pdf") as tf:
                    tf.write(body)
                    tf.flush()
                    raw_text = extract_text_from_pdf(Path(tf.name))
            else:
                raw_text = re.sub(r"<[^>]+>", "\n", body.decode("utf-8", errors="replace"))

    work_meta = {
        "id": 0,
        "type_code": args.type_code.upper(),
        "number": args.number,
        "year": args.year,
        "title_id": args.title,
        "issuer_region": args.issuer_region,
        "source_url": source_url,
        "frbr_uri": f"/akn/id/act/{args.type_code.lower()}/{args.year}/{args.number}",
        "firecrawl_meta": {k: meta_extra.get(k) for k in ("title", "statusCode") if k in meta_extra},
    }
    items = segment_regulation_text(raw_text, work_meta=work_meta)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Generated {len(items)} fresh items -> {args.out}")


if __name__ == "__main__":
    main()
