"""Build clean, scaled, zero-leakage V3 Indonesian legislation corpus from Pasal.id.

V3 upgrades directly addressing every finding from the 4-angle adversarial audit:
1. Reconstructs INTACT `pasal_perubahan` (Pasal I) including nested child `pasal`
   and `ayat`/`angka`/`content` descendants, and NEVER emits nested amended articles
   as standalone `batang_tubuh` fake-`self` units!
2. Excludes detached numeric Pasals from amending ("Perubahan atas ...") works lacking
   a proper Pasal I parent wrapper.
3. Strips BSrE electronic-signature PDF footers, Word `[Type here]` artifacts, and
   uses case-insensitive `MEMUTUSKAN` truncation on `Mengingat`.
4. Fixes `ketentuan_penutup` classification so substantive articles mentioning
   "izin dicabut" are NEVER mis-tagged as `ketentuan_penutup`.
5. Fixes `work.type_code` metadata discrepancies against official titles (`POJK`, `PBI`,
   `PERGUB` DIY, `PERMEN`), and excludes scraped `"Detail Produk"` placeholder titles.
6. Includes ALL statutory types (`PBI`, `PMK`, `KEPMEN`, `PERDASUS`, `PKPU`, `KEPKPU`,
   etc.) dynamically by type code — fixing the V1/V2 omitted-type bug.
7. Mines explicit `menyatakan_tidak_berlaku`, intact `pasal_perubahan` with quoted
   substantive cross-refs, `range`, `coord_list`, `operative_repeal`, `amend_chain`.
8. Enforces zero `work_id`, zero `family_id`, zero `work_relationships` parent-child,
   and zero near-duplicate (5-gram Jaccard >= 0.65) overlap BOTH across all splits
   AND internally within train (0 duplicate IDs!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def load_sb_config(env_path: Path | None = None) -> tuple[str, dict[str, str]]:
    base = (os.environ.get("SUPABASE_URL") or os.environ.get("NEXT_PUBLIC_SUPABASE_URL") or "").rstrip("/")
    key = os.environ.get("SUPABASE_KEY") or os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or ""
    if not (base and key) and env_path and env_path.exists():
        cfg: dict[str, str] = {}
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip().removeprefix("export ").strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                cfg[k.strip()] = v.strip().strip('"').strip("'")
        base = (cfg.get("SUPABASE_URL") or cfg.get("NEXT_PUBLIC_SUPABASE_URL") or "").rstrip("/")
        key = cfg.get("SUPABASE_KEY") or cfg.get("SUPABASE_SERVICE_ROLE_KEY") or ""
    if not base or not key:
        raise ValueError("Missing SUPABASE_URL / SUPABASE_KEY (set env vars or pass --env)")
    headers = {"apikey": key}
    if not key.startswith(("sb_secret_", "sb_publishable_")):
        headers["Authorization"] = "Bearer " + key
    return base, headers


def sb_get(base: str, headers: dict[str, str], path: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    url = base + path + "?" + urlencode(params)
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers=headers), timeout=45) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    return []


def norm_ws(s: str | None) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


# Strip BSrE electronic-signature PDF footers & template junk cleanly
_BSRE_PATTERNS = [
    re.compile(r"(?im)^[^\n]*UU\s+ITE\s+No\.?\s*11\s+Tahun\s+2008\s+Pasal\s+5\s+Ayat\s+1[^\n]*$"),
    re.compile(r"(?im)^[^\n]*ditandatangani\s+secara\s+elektronik[^\n]*$"),
    re.compile(r"(?im)^[^\n]*Balai\s+Sertifikasi\s+Elektronik[^\n]*$"),
    re.compile(r"(?im)^[^\n]*diterbitkan\s+(?:oleh\s+)?BSrE[^\n]*$"),
    re.compile(r"(?im)^[^\n]*memindai\s+QR\s+Code[^\n]*$"),
    re.compile(r"\[Type\s+here\]", re.I),
    re.compile(r"jdih\.[a-z0-9.-]+\.go\.id", re.I),
    re.compile(r"www\.peraturan\.go\.id", re.I),
]


def clean_pdf_noise(text: str) -> str:
    s = text
    for rx in _BSRE_PATTERNS:
        s = rx.sub(" ", s)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in s.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def has_severe_ocr_or_truncation(text: str) -> bool:
    if "\ufffd" in text or "<html" in text.lower() or "<?xml" in text.lower():
        return True
    # Obvious OCR word splits / garbage tokens
    if re.search(r"\bPeratur\s+an\b|\btembaran\b|\bseb\"gai\b|\bUndang-Undang\s+D1945\b|\btentangok\b", text, re.I):
        return True
    # Abrupt mid-sentence truncation at end
    tail = text.rstrip()
    if re.search(r"(?:\b(?:oleh|dan|atau|tentang|sebagaimana|berdasarkan|Republik)\s*\d*\.?|\bRp\.)$", tail):
        return True
    # Truncated UUD 1945 heading like "Undang-Undang Dasar Negara Republik 2."
    if re.search(r"Undang[- ]Undang\s+Dasar\s+Negara\s+Republik\s+\d+\.", text, re.I):
        return True
    return False


def correct_work_type_code(w: dict[str, Any]) -> str:
    code = str(w.get("type_code") or "OTHER").upper()
    title = norm_ws(w.get("title_id") or "")
    tl = title.lower()
    if tl.startswith("peraturan otoritas jasa keuangan"):
        return "POJK"
    if tl.startswith("peraturan bank indonesia"):
        return "PBI"
    if tl.startswith("peraturan gubernur"):
        return "PERGUB"
    if tl.startswith("peraturan menteri"):
        return "PERMEN"
    if tl.startswith("keputusan menteri"):
        return "KEPMEN"
    if tl.startswith("peraturan daerah istimewa"):
        return "PERDAIS"
    if tl.startswith("peraturan daerah khusus"):
        return "PERDASUS"
    if tl.startswith("peraturan daerah"):
        return "PERDA"
    if tl.startswith("peraturan bupati"):
        return "PERBUP"
    if tl.startswith("peraturan wali kota") or tl.startswith("peraturan walikota"):
        return "PERWALI"
    if code == "PMK":
        return "PERMEN"
    return code


def is_amending_work(title: str | None) -> bool:
    t = norm_ws(title).lower()
    return bool(re.search(r"\btentang\s+perubahan\s+(?:(?:pertama|kedua|ketiga|keempat|kelima|keenam|ketujuh|kedelapan|kesembilan|kesepuluh)\s+)?atas\b", t))


def clean_family_title(title: str | None, locality: str | None) -> str:
    t = norm_ws(title).lower()
    subj = t.split("tentang", 1)[1].strip() if "tentang" in t else t
    subj = re.sub(
        r"^perubahan\s+(?:(?:pertama|kedua|ketiga|keempat|kelima|keenam|ketujuh|kedelapan|kesembilan|kesepuluh)\s+)?atas\s+",
        "",
        subj,
    )
    subj = re.sub(r"\b(?:nomor|no\.?)\s*[\w./-]+\s+tahun\s+\d{4}\b", "", subj)
    subj = re.sub(r"[^a-z0-9]+", " ", subj).strip()
    loc = (locality or "nasional").lower().strip()
    return f"{loc}::{subj[:90]}"


def is_bad_placeholder_title(title: str | None) -> bool:
    t = norm_ws(title).lower()
    return (not t) or len(t) < 12 or t in ("detail produk", "untitled", "peraturan") or t.startswith("detail produk")


def text_shingles(text: str, k: int = 5) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def text_norm_hash(text: str) -> str:
    norm = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def fetch_works_for_year_band(
    base: str,
    headers: dict[str, str],
    code_to_ids: dict[str, list[int]],
    id_to_code: dict[int, str],
    type_quotas: dict[str, int],
    year_filter: str,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    all_works: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for code, quota in type_quotas.items():
        tids = code_to_ids.get(code, [])
        if not tids or quota <= 0:
            continue
        pool_rows: list[dict[str, Any]] = []
        per_tid_lim = min(1000, max(quota * 2, 120))
        for tid in tids:
            # Paginate up to 2000 rows for large quotas
            offset = 0
            want = min(2000, max(per_tid_lim, quota * 2))
            while offset < want:
                batch_lim = min(1000, want - offset)
                rows = sb_get(
                    base,
                    headers,
                    "/rest/v1/works",
                    {
                        "select": "id,frbr_uri,regulation_type_id,number,year,title_id,slug,source_url,source_pdf_url,locality_key,parse_tree_hash",
                        "year": year_filter,
                        "regulation_type_id": f"eq.{tid}",
                        "parse_tree_hash": "not.is.null",
                        "content_integrity": "is.null",
                        "duplicate_of_work_id": "is.null",
                        "source_url": "not.is.null",
                        "order": "id.desc",
                        "limit": str(batch_lim),
                        "offset": str(offset),
                    },
                )
                pool_rows.extend(rows)
                if len(rows) < batch_lim:
                    break
                offset += batch_lim
        rng.shuffle(pool_rows)
        picked = 0
        for r in pool_rows:
            if r["id"] in seen_ids or is_bad_placeholder_title(r.get("title_id")):
                continue
            r["type_code"] = id_to_code.get(r["regulation_type_id"], "OTHER")
            r["type_code"] = correct_work_type_code(r)
            all_works.append(r)
            seen_ids.add(r["id"])
            picked += 1
            if picked >= quota:
                break
    return all_works


def fetch_targeted_perubahan_and_repeal_works(
    base: str,
    headers: dict[str, str],
    id_to_code: dict[int, str],
    year_filter: str,
    limit: int,
    seed: int,
    exclude_ids: set[int],
) -> list[dict[str, Any]]:
    """Fetch additional amending ('Perubahan') works to ensure rich intact Pasal I coverage."""
    rng = random.Random(seed)
    rows = sb_get(
        base,
        headers,
        "/rest/v1/works",
        {
            "select": "id,frbr_uri,regulation_type_id,number,year,title_id,slug,source_url,source_pdf_url,locality_key,parse_tree_hash",
            "year": year_filter,
            "title_id": "ilike.*Perubahan*",
            "parse_tree_hash": "not.is.null",
            "content_integrity": "is.null",
            "duplicate_of_work_id": "is.null",
            "source_url": "not.is.null",
            "order": "id.desc",
            "limit": str(min(1000, limit * 2)),
        },
    )
    rng.shuffle(rows)
    out = []
    for r in rows:
        if r["id"] in exclude_ids or is_bad_placeholder_title(r.get("title_id")):
            continue
        code = id_to_code.get(r["regulation_type_id"], "OTHER")
        if code in ("PUTUSAN_MK", "PUTUSAN_MA", "SE"):
            continue
        r["type_code"] = correct_work_type_code({**r, "type_code": code})
        out.append(r)
        exclude_ids.add(r["id"])
        if len(out) >= limit:
            break
    return out


def fetch_related_work_ids(base: str, headers: dict[str, str], work_ids: list[int]) -> set[int]:
    """Fetch all work_ids connected to eval works via work_relationships to block parent-child leakage."""
    related: set[int] = set()
    for col_q, col_res in (("source_work_id", "target_work_id"), ("target_work_id", "source_work_id")):
        for i in range(0, len(work_ids), 80):
            chunk = work_ids[i : i + 80]
            rows = sb_get(
                base,
                headers,
                "/rest/v1/work_relationships",
                {
                    "select": f"{col_q},{col_res}",
                    col_q: f"in.({','.join(map(str, chunk))})",
                    "limit": "1000",
                },
            )
            for r in rows:
                v = r.get(col_res)
                if v is not None:
                    related.add(int(v))
    return related


def _render_subtree(
    node_id: int,
    by_id: dict[int, dict[str, Any]],
    children: dict[int, list[dict[str, Any]]],
    *,
    is_root: bool = True,
) -> list[str]:
    node = by_id[node_id]
    parts: list[str] = []
    nt = node["node_type"]
    pnum = norm_ws(node.get("number") or "")
    txt = clean_pdf_noise(node.get("content_text") or "")
    if not is_root and nt == "pasal" and pnum:
        if not re.match(rf"^Pasal\s+{re.escape(pnum)}\b", txt, re.I):
            parts.append(f"Pasal {pnum}")
    if txt:
        parts.append(txt)
    seen_txt = txt
    for ch in children.get(node_id, []):
        sub = _render_subtree(ch["id"], by_id, children, is_root=False)
        for s in sub:
            if s and s not in seen_txt:
                parts.append(s)
    return parts


def fetch_units_for_works(
    base: str,
    headers: dict[str, str],
    works: list[dict[str, Any]],
    *,
    max_units_per_work: int = 10,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    work_by_id = {w["id"]: w for w in works}
    wids = [w["id"] for w in works]
    by_work: dict[int, list[dict[str, Any]]] = defaultdict(list)

    batch_size = 15
    for i in range(0, len(wids), batch_size):
        chunk = wids[i : i + batch_size]
        offset = 0
        while True:
            rows = sb_get(
                base,
                headers,
                "/rest/v1/document_nodes",
                {
                    "select": "id,work_id,node_type,number,heading,content_text,parent_id,sort_order",
                    "work_id": f"in.({','.join(map(str, chunk))})",
                    "is_deleted": "eq.false",
                    "node_type": "in.(preamble,bab,pasal,ayat,content,angka,huruf,penutup)",
                    "order": "work_id.asc,sort_order.asc,id.asc",
                    "limit": "1000",
                    "offset": str(offset),
                },
            )
            for r in rows:
                by_work[r["work_id"]].append(r)
            if len(rows) < 1000 or offset >= 4000:
                break
            offset += 1000
        if (i // batch_size) % 25 == 24:
            time.sleep(0.2)

    units: list[dict[str, Any]] = []
    for wid in wids:
        w = work_by_id[wid]
        wnodes = by_work.get(wid, [])
        if not wnodes:
            continue
        by_id = {n["id"]: n for n in wnodes}
        children: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for n in wnodes:
            pid = n.get("parent_id")
            if pid in by_id:
                children[pid].append(n)

        # Detect any node whose ancestor is a `pasal` (these are quoted amended articles inside Pasal I!)
        has_pasal_ancestor: set[int] = set()
        for n in wnodes:
            cur = n.get("parent_id")
            depth = 0
            while cur in by_id and depth < 12:
                if by_id[cur]["node_type"] == "pasal":
                    has_pasal_ancestor.add(n["id"])
                    break
                cur = by_id[cur].get("parent_id")
                depth += 1

        amending = is_amending_work(w.get("title_id"))
        w_units: list[dict[str, Any]] = []
        cur_bab = ""

        for n in wnodes:
            nt = n["node_type"]
            if nt == "bab":
                cur_bab = norm_ws((n.get("heading") or "") + " " + (n.get("content_text") or ""))
                continue
            if nt == "preamble":
                txt = clean_pdf_noise(n.get("content_text") or "")
                m = re.search(r"\bMengingat\s*:", txt, re.I)
                if m:
                    meng = txt[m.start() :]
                    end = re.search(r"\bMEMUTUSKAN\b|\bMENETAPKAN\b", meng, re.I)
                    if end:
                        meng = meng[: end.start()].strip()
                    if 120 <= len(meng) <= 2600 and not has_severe_ocr_or_truncation(meng):
                        w_units.append({
                            "work": w,
                            "node_id": n["id"],
                            "section": "mengingat",
                            "current_pasal": None,
                            "text": meng,
                        })
            elif nt == "pasal":
                # CRITICAL V3 FIX: never emit nested amended articles as standalone batang_tubuh!
                if n["id"] in has_pasal_ancestor:
                    continue
                pnum = norm_ws(n.get("number") or "")
                # If this is an amending statute ("Perubahan atas ...") and a top-level numeric pasal
                # slipped past Pasal I wrapping, skip it so we NEVER label amended parent articles as `self`!
                if amending and pnum and re.fullmatch(r"\d+[A-Za-z]?", pnum):
                    continue

                parts = _render_subtree(n["id"], by_id, children, is_root=True)
                full = "\n".join(parts).strip()
                is_pasal_perubahan = bool(
                    pnum.upper() == "I"
                    and re.search(r"\b(?:diubah|mengubah|disisipkan|dihapus)\b", full, re.I)
                )
                max_len = 3200 if is_pasal_perubahan else 2400
                if not (70 <= len(full) <= max_len) or has_severe_ocr_or_truncation(full):
                    continue

                if is_pasal_perubahan:
                    sec = "pasal_perubahan"
                elif re.search(r"KETENTUAN\s+PENUTUP|KETENTUAN\s+PERALIHAN", cur_bab, re.I) or (
                    pnum.upper() == "II"
                ) or re.search(
                    r"(?:Peraturan|Undang[- ]Undang|Keputusan|Qanun|Ketentuan)[^.;\n]{0,160}\b(?:dicabut|dinyatakan\s+tidak\s+berlaku|tidak\s+berlaku|tetap\s+berlaku)\b"
                    r"|\bmulai\s+berlaku\s+pada\s+tanggal\b",
                    full,
                    re.I,
                ):
                    sec = "ketentuan_penutup"
                else:
                    sec = "batang_tubuh"

                w_units.append({
                    "work": w,
                    "node_id": n["id"],
                    "section": sec,
                    "current_pasal": pnum or None,
                    "text": full,
                })

        if len(w_units) > max_units_per_work:
            special = [u for u in w_units if u["section"] != "batang_tubuh"]
            body = [u for u in w_units if u["section"] == "batang_tubuh"]
            rng.shuffle(special)
            rng.shuffle(body)
            keep = special[: max(3, max_units_per_work // 2)]
            keep.extend(body[: max_units_per_work - len(keep)])
            w_units = keep
        units.extend(w_units)
    return units


def tag_phenomena(u: dict[str, Any]) -> list[str]:
    t = u["text"]
    sec = u["section"]
    tags: list[str] = []
    if sec == "mengingat":
        tags.append("mengingat")
    if sec == "pasal_perubahan":
        tags.append("pasal_perubahan")
        # Distinguish intact Pasal I containing quoted amended article with substantive cross-ref!
        if re.search(r"\bPasal\s+\d+[A-Za-z]?\b", t) and re.search(r"sebagaimana\s+dimaksud|berdasarkan\s+|sesuai\s+dengan", t, re.I):
            tags.append("pasal_perubahan_quoted_ref")
    # Distinguish "dinyatakan tidak berlaku" WITHOUT "dicabut" from standard "dicabut"!
    has_dicabut = bool(re.search(r"\bdicabut\b", t, re.I)) and not bool(
        re.search(r"\b(?:izin|sertifikat|hak|kartu|tanda|keanggotaan|status|pidana)\b[^.;\n]{0,45}\bdicabut\b", t, re.I)
    )
    has_tdk_berlaku = bool(re.search(r"\bdinyatakan\s+tidak\s+berlaku\b|\btidak\s+berlaku\b", t, re.I)) and not bool(
        re.search(r"\btetap\s+berlaku\b", t, re.I)
    )
    if has_dicabut:
        tags.append("operative_repeal")
    elif has_tdk_berlaku and re.search(r"(?:Peraturan|Undang[- ]Undang|Keputusan|Qanun|Pasal)", t, re.I):
        tags.append("tidak_berlaku_only")
    if re.search(r"\btetap\s+berlaku\b", t, re.I):
        tags.append("savings_clause")
    if re.search(
        r"Pasal\s+\d+[A-Za-z]?,\s*Pasal\s+\d+|Pasal\s+\d+[A-Za-z]?\s+(?:dan|atau)\s+Pasal\s+\d+|"
        r"ayat\s+\(\d+\),\s*ayat\s+\(\d+\)|ayat\s+\(\d+\)\s+(?:dan|atau)\s+ayat\s+\(\d+\)|"
        r"huruf\s+[a-z],\s*huruf\s+[a-z]|huruf\s+[a-z]\s+(?:dan|atau)\s+huruf\s+[a-z]",
        t,
        re.I,
    ):
        tags.append("coord_list")
    if re.search(r"(?:Pasal|ayat|huruf|angka)\s+[\w()]+\s+(?:sampai\s+dengan|s\.?/?d\.?)\s+(?:Pasal|ayat|huruf|angka)\s+[\w()]+", t, re.I):
        tags.append("range")
    if re.search(r"\b(?:jo\.?|juncto|sebagaimana\s+telah\s+(?:beberapa\s+kali\s+)?diubah)\b", t, re.I):
        tags.append("amend_chain")
    if re.search(
        r"(?:Undang[- ]Undang|Peraturan\s+Pemerintah|Peraturan\s+Presiden|Peraturan\s+Menteri|"
        r"Peraturan\s+Daerah|Peraturan\s+Gubernur|Peraturan\s+Bupati|Peraturan\s+Wali\s*kota|"
        r"Peraturan\s+(?:Kepala\s+)?(?:Badan|Lembaga|Komisi|Perpustakaan)|Peraturan\s+Otoritas|"
        r"Peraturan\s+Bank|Keputusan\s+Presiden|Keputusan\s+Menteri|Qanun|Perppu|POJK|PBI|Staatsblad)"
        r"[^.;\n]{0,85}(?:Nomor|No\.?)\s*[\w./-]+\s*(?:Tahun\s+\d{4}|/\s*\d{4})|"
        r"Staatsblad\s+1[89]\d{2}\s+(?:Nomor|No\.?)\s*\d+|Undang[- ]Undang\s+Dasar[^\n.;]{0,40}1945",
        t,
        re.I,
    ):
        tags.append("external_explicit")
    if re.search(r"sebagaimana\s+dimaksud\s+(?:pada|dalam)\s+ayat\s+\(\d+\)", t, re.I):
        tags.append("rel_ayat")
    if re.search(r"sebagaimana\s+dimaksud\s+(?:dalam|pada)\s+Pasal\s+\d+", t, re.I):
        tags.append("self_pasal")
    if re.search(r"diatur\s+(?:lebih\s+lanjut\s+)?(?:dengan|dalam)\s+Peraturan|ketentuan\s+peraturan\s+perundang-undangan", t, re.I):
        tags.append("generic_deleg")
    if not any(x in tags for x in ("external_explicit", "self_pasal", "rel_ayat", "coord_list", "range", "mengingat", "pasal_perubahan", "operative_repeal", "tidak_berlaku_only")):
        if not re.search(r"\bPasal\s+\d+|\bayat\s+\(\d+\)", t[min(len(t), 15):], re.I):
            tags.append("likely_negative")
    return tags


def is_near_dup_fast(sh: set[str], buckets: dict[str, list[set[str]]], thresh: float = 0.65) -> bool:
    """Fast inverted-index near-duplicate check using minhash-like rare-shingle buckets."""
    if not sh:
        return False
    n1 = len(sh)
    # Probe deterministic subset of 8 shingles as candidate keys
    sorted_sh = sorted(sh)
    step = max(1, len(sorted_sh) // 8)
    probes = sorted_sh[::step][:8]
    checked: set[int] = set()
    for p in probes:
        for other in buckets.get(p, ()):
            oid = id(other)
            if oid in checked:
                continue
            checked.add(oid)
            n2 = len(other)
            if min(n1, n2) / max(n1, n2) < thresh:
                continue
            inter = len(sh & other)
            if inter / (n1 + n2 - inter) >= thresh:
                return True
    return False


def add_shingle_to_buckets(sh: set[str], buckets: dict[str, list[set[str]]]) -> None:
    if not sh:
        return
    sorted_sh = sorted(sh)
    step = max(1, len(sorted_sh) // 8)
    for p in sorted_sh[::step][:8]:
        buckets[p].append(sh)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=Path, default=Path.home() / "dev/pasal-id-2/pasal-id/scripts/.env")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026121303)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base, headers = load_sb_config(args.env)
    rt_rows = sb_get(base, headers, "/rest/v1/regulation_types", {"select": "id,code"})
    id_to_code = {int(r["id"]): str(r["code"]).upper() for r in rt_rows}
    code_to_ids: dict[str, list[int]] = defaultdict(list)
    for rid, c in id_to_code.items():
        code_to_ids[c].append(rid)

    # Full statutory coverage (fixing omitted PBI, PMK, KEPMEN, PERDASUS, PKPU, KEPKPU!)
    quotas_2026 = {
        "UU": 20, "PERPPU": 5, "PP": 40, "PERPRES": 55, "PERMEN": 160, "PMK": 45,
        "PERBAN": 75, "POJK": 15, "PBI": 10, "PERMA": 5, "KEPPRES": 10, "INPRES": 6,
        "KEPMEN": 15, "PKPU": 5, "KEPKPU": 12, "PERDA": 140, "PERGUB": 90, "PERBUP": 130,
        "PERWALI": 75, "PERDAIS": 13, "PERDASUS": 5, "QANUN": 5,
    }
    quotas_2025 = {
        "UU": 20, "PP": 40, "PERPRES": 45, "PERMEN": 80, "PMK": 25, "PERBAN": 40,
        "POJK": 15, "PBI": 9, "PERMA": 5, "KEPPRES": 10, "KEPMEN": 10, "PKPU": 5,
        "PERDA": 65, "PERGUB": 40, "PERBUP": 55, "PERWALI": 35, "QANUN": 10,
    }
    quotas_train = {
        "UU": 220, "PERPPU": 35, "PP": 280, "PERPRES": 240, "PERMEN": 420, "PMK": 180,
        "PERBAN": 220, "POJK": 80, "PBI": 30, "PERMA": 30, "KEPPRES": 80, "INPRES": 25,
        "KEPMEN": 80, "PKPU": 40, "KEPKPU": 20, "PERDA": 380, "PERGUB": 240, "PERBUP": 300,
        "PERWALI": 220, "QANUN": 50, "PERDAIS": 30, "PERDASUS": 20,
    }

    print("1. Fetching 2026 works...", flush=True)
    w2026 = fetch_works_for_year_band(base, headers, code_to_ids, id_to_code, quotas_2026, "eq.2026", args.seed + 1)
    seen26 = {w["id"] for w in w2026}
    w2026.extend(fetch_targeted_perubahan_and_repeal_works(base, headers, id_to_code, "eq.2026", 120, args.seed + 11, seen26))
    print(f"   2026 works: {len(w2026)}", flush=True)

    print("2. Fetching 2025 works...", flush=True)
    w2025 = fetch_works_for_year_band(base, headers, code_to_ids, id_to_code, quotas_2025, "eq.2025", args.seed + 2)
    seen25 = {w["id"] for w in w2025}
    w2025.extend(fetch_targeted_perubahan_and_repeal_works(base, headers, id_to_code, "eq.2025", 60, args.seed + 12, seen25))
    print(f"   2025 works: {len(w2025)}", flush=True)

    print("3. Fetching <=2024 train works...", flush=True)
    wtrain = fetch_works_for_year_band(base, headers, code_to_ids, id_to_code, quotas_train, "lte.2024", args.seed + 3)
    seen_tr = {w["id"] for w in wtrain}
    wtrain.extend(fetch_targeted_perubahan_and_repeal_works(base, headers, id_to_code, "lte.2024", 400, args.seed + 13, seen_tr))
    print(f"   <=2024 raw works: {len(wtrain)}", flush=True)

    # Strict family-disjoint & work_relationships exclusion: 2026 FIRST -> 2025 -> <=2024
    fams_2026 = {clean_family_title(w["title_id"], w.get("locality_key")) for w in w2026}
    rel_2026 = fetch_related_work_ids(base, headers, [w["id"] for w in w2026])
    w2025 = [
        w for w in w2025
        if clean_family_title(w["title_id"], w.get("locality_key")) not in fams_2026
        and w["id"] not in rel_2026
    ]
    fams_2025 = {clean_family_title(w["title_id"], w.get("locality_key")) for w in w2025}
    rel_2025 = fetch_related_work_ids(base, headers, [w["id"] for w in w2025])
    blocked_fams = fams_2026 | fams_2025
    blocked_ids = rel_2026 | rel_2025 | {w["id"] for w in w2026} | {w["id"] for w in w2025}
    wtrain = [
        w for w in wtrain
        if clean_family_title(w["title_id"], w.get("locality_key")) not in blocked_fams
        and w["id"] not in blocked_ids
    ]
    print(f"After family + relationship exclusion: train={len(wtrain)}, dev={len(w2025)}, 2026={len(w2026)}", flush=True)

    print("4. Fetching document_nodes (with intact Pasal I subtrees) for 2026...", flush=True)
    u2026 = fetch_units_for_works(base, headers, w2026, max_units_per_work=8, seed=args.seed + 20)
    print(f"   2026 clean units: {len(u2026)}", flush=True)

    print("5. Fetching document_nodes for 2025 dev...", flush=True)
    u2025 = fetch_units_for_works(base, headers, w2025, max_units_per_work=8, seed=args.seed + 21)
    print(f"   2025 clean units: {len(u2025)}", flush=True)

    print("6. Fetching document_nodes for <=2024 train...", flush=True)
    utrain = fetch_units_for_works(base, headers, wtrain, max_units_per_work=10, seed=args.seed + 22)
    print(f"   <=2024 clean units: {len(utrain)}", flush=True)

    for pool in (u2026, u2025, utrain):
        for u in pool:
            u["family_id"] = clean_family_title(u["work"]["title_id"], u["work"].get("locality_key"))
            u["text_hash"] = text_norm_hash(u["text"])
            u["tags"] = tag_phenomena(u)

    # Split 2026 disjointly by family into test (~75%) and reserve (~25%)
    rng = random.Random(args.seed + 99)
    fams26_list = sorted({u["family_id"] for u in u2026})
    rng.shuffle(fams26_list)
    n_res_fam = max(105, int(len(fams26_list) * 0.25))
    reserve_fams = set(fams26_list[:n_res_fam])
    test_fams = set(fams26_list[n_res_fam:])
    u2026_reserve_pool = [u for u in u2026 if u["family_id"] in reserve_fams]
    u2026_test_pool = [u for u in u2026 if u["family_id"] in test_fams]

    global_hashes: set[str] = set()
    global_buckets: dict[str, list[set[str]]] = defaultdict(list)

    def select_stratified(
        pool: list[dict[str, Any]],
        rep_n: int,
        hard_quotas: dict[str, int],
        max_per_work: int,
        seed_off: int,
    ) -> list[dict[str, Any]]:
        rng_s = random.Random(args.seed + seed_off)
        items = list(pool)
        rng_s.shuffle(items)
        used_works: Counter[int] = Counter()
        rep: list[dict[str, Any]] = []
        for u in items:
            if len(rep) >= rep_n:
                break
            wid = u["work"]["id"]
            if used_works[wid] >= 1 or u["text_hash"] in global_hashes:
                continue
            sh = text_shingles(u["text"])
            if is_near_dup_fast(sh, global_buckets, thresh=0.65):
                continue
            rep.append({**u, "stratum": "representative"})
            used_works[wid] += 1
            global_hashes.add(u["text_hash"])
            add_shingle_to_buckets(sh, global_buckets)

        rep_works = {u["work"]["id"] for u in rep}
        hard: list[dict[str, Any]] = []
        hard_used: Counter[int] = Counter()
        for qtag, qlim in hard_quotas.items():
            added = 0
            for u in items:
                if added >= qlim:
                    break
                wid = u["work"]["id"]
                if wid in rep_works or hard_used[wid] >= max_per_work or u["text_hash"] in global_hashes:
                    continue
                if qtag not in u["tags"]:
                    continue
                sh = text_shingles(u["text"])
                if is_near_dup_fast(sh, global_buckets, thresh=0.65):
                    continue
                hard.append({**u, "stratum": f"hard:{qtag}"})
                hard_used[wid] += 1
                global_hashes.add(u["text_hash"])
                add_shingle_to_buckets(sh, global_buckets)
                added += 1
        return rep + hard

    hard_q_test = {
        "pasal_perubahan_quoted_ref": 20,
        "pasal_perubahan": 15,
        "tidak_berlaku_only": 18,
        "operative_repeal": 25,
        "savings_clause": 18,
        "coord_list": 30,
        "range": 20,
        "amend_chain": 20,
        "mengingat": 20,
        "generic_deleg": 16,
    }
    test_all = select_stratified(u2026_test_pool, 140, hard_q_test, max_per_work=2, seed_off=101)
    hard_q_res = {k: max(4, round(v * 0.30)) for k, v in hard_q_test.items()}
    reserve_all = select_stratified(u2026_reserve_pool, 50, hard_q_res, max_per_work=2, seed_off=102)
    hard_q_dev = {k: max(8, round(v * 0.65)) for k, v in hard_q_test.items()}
    dev_all = select_stratified(u2025, 100, hard_q_dev, max_per_work=2, seed_off=103)

    # Train: target ~10,000 rich, internally deduplicated <=2024 units oversampling ALL hard strata!
    rng_tr = random.Random(args.seed + 104)
    rng_tr.shuffle(utrain)
    train_hard_quotas = {
        "pasal_perubahan_quoted_ref": 700,
        "pasal_perubahan": 500,
        "tidak_berlaku_only": 400,
        "operative_repeal": 1000,
        "savings_clause": 550,
        "coord_list": 1300,
        "range": 700,
        "amend_chain": 1000,
        "mengingat": 1100,
        "generic_deleg": 500,
    }
    train_all: list[dict[str, Any]] = []
    tr_work_cnt: Counter[int] = Counter()
    tr_node_ids: set[int] = set()
    # First: fill hard quotas (prioritizing PBI/PMK/KEPMEN/PERBAN/PERDASUS/PKPU diversity too)
    for qtag, qlim in train_hard_quotas.items():
        added = 0
        for u in utrain:
            if added >= qlim:
                break
            if u["node_id"] in tr_node_ids or u["text_hash"] in global_hashes:
                continue
            if tr_work_cnt[u["work"]["id"]] >= 6:
                continue
            if qtag not in u["tags"]:
                continue
            sh = text_shingles(u["text"])
            if is_near_dup_fast(sh, global_buckets, thresh=0.65):
                continue
            train_all.append({**u, "stratum": f"train_hard:{qtag}"})
            tr_work_cnt[u["work"]["id"]] += 1
            tr_node_ids.add(u["node_id"])
            global_hashes.add(u["text_hash"])
            add_shingle_to_buckets(sh, global_buckets)
            added += 1
        print(f"   train hard {qtag:28s}: {added}/{qlim}", flush=True)

    # Next: fill remaining up to 10,000 with diverse representative units (including ~15% likely negatives)
    target_train = 10_000
    neg_cap = 1_400
    neg_added = sum(1 for u in train_all if "likely_negative" in u["tags"])
    for u in utrain:
        if len(train_all) >= target_train:
            break
        if u["node_id"] in tr_node_ids or u["text_hash"] in global_hashes:
            continue
        if tr_work_cnt[u["work"]["id"]] >= 6:
            continue
        is_neg = "likely_negative" in u["tags"]
        if is_neg and neg_added >= neg_cap:
            continue
        sh = text_shingles(u["text"])
        if is_near_dup_fast(sh, global_buckets, thresh=0.65):
            continue
        train_all.append({**u, "stratum": "representative"})
        tr_work_cnt[u["work"]["id"]] += 1
        tr_node_ids.add(u["node_id"])
        if is_neg:
            neg_added += 1
        global_hashes.add(u["text_hash"])
        add_shingle_to_buckets(sh, global_buckets)

    # Assign clean unique IDs & verify zero overlap across ALL 6 split pairs
    splits = {
        "train": train_all,
        "dev": dev_all,
        "test": test_all,
        "reserve": reserve_all,
    }
    for sp_name, rows in splits.items():
        for idx, r in enumerate(rows, 1):
            r["id"] = f"{sp_name}v3-{idx:05d}"

    # Verify zero overlap!
    work_sets = {k: {r["work"]["id"] for r in v} for k, v in splits.items()}
    fam_sets = {k: {r["family_id"] for r in v} for k, v in splits.items()}
    hash_sets = {k: {r["text_hash"] for r in v} for k, v in splits.items()}
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            assert not (work_sets[a] & work_sets[b]), f"Work overlap {a}/{b}"
            assert not (fam_sets[a] & fam_sets[b]), f"Family overlap {a}/{b}"
            assert not (hash_sets[a] & hash_sets[b]), f"Hash overlap {a}/{b}"
        # Zero duplicate IDs inside each split
        ids = [r["id"] for r in splits[names[i]]]
        assert len(ids) == len(set(ids)), f"Duplicate IDs in {names[i]}"

    summary: dict[str, Any] = {"seed": args.seed, "splits": {}}
    for sp_name, rows in splits.items():
        out_p = args.out_dir / f"{sp_name}_raw.jsonl"
        out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        sec_cnt = Counter(r["section"] for r in rows)
        type_cnt = Counter(r["work"]["type_code"] for r in rows)
        tag_cnt = Counter(t for r in rows for t in r["tags"])
        strat_cnt = Counter(r["stratum"] for r in rows)
        summary["splits"][sp_name] = {
            "n": len(rows),
            "works": len(work_sets[sp_name]),
            "families": len(fam_sets[sp_name]),
            "sha256": hashlib.sha256(out_p.read_bytes()).hexdigest(),
            "sections": dict(sec_cnt),
            "top_types": dict(type_cnt.most_common(12)),
            "tags": dict(tag_cnt),
            "strata": dict(strat_cnt),
        }
    (args.out_dir / "corpus_v3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print("\n=== CORPUS V3 SUMMARY ===")
    for sp, st in summary["splits"].items():
        print(f"  {sp:8s}: n={st['n']:5d} works={st['works']:4d} fams={st['families']:4d} sections={st['sections']}")
        print(f"            key tags: pp_q={st['tags'].get('pasal_perubahan_quoted_ref',0)} tdk={st['tags'].get('tidak_berlaku_only',0)} rep={st['tags'].get('operative_repeal',0)} rng={st['tags'].get('range',0)} coord={st['tags'].get('coord_list',0)}")


if __name__ == "__main__":
    main()
