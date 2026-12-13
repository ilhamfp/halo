"""Deterministic baselines for PasalCrossRef (V3 — non-strawman upgraded regex).

Includes:
1. prod_extract_citations: faithful replica of Pasal.id scripts/extract_citations.py
   (legacy UU-only regex; note it outputs no relation/scope in production).
2. prod_web_crossref: faithful replica of Pasal.id apps/web/src/lib/crossref.ts
   (legacy web hyperlink tokenizer; note it outputs no relation/scope in production).
3. upgraded_regex: genuinely strong hand-engineered multi-instrument deterministic parser
   supporting 25+ regulation types (including PERMEN, PERBAN, PERDA, PERGUB, PERBUP,
   PERWALI, QANUN, POJK, PBI, KEPMEN, KEPPRES, Staatsblad), negative-lookahead issuer
   extraction (fixing the greedy 'Nomor' capture bug), coordinated-list expansion,
   ranges, amendment/repeal chain heuristics, and pasal_perubahan header guards.
"""
from __future__ import annotations

import json
import re
from typing import Any

# ---- 1. Exact replica of scripts/extract_citations.py ----
PROD_CROSS_REF = re.compile(
    r"(?:sebagaimana\s+dimaksud\s+(?:dalam|pada)\s+)?"
    r"Pasal\s+(\d+[A-Z]?)"
    r"(?:\s+ayat\s+\((\d+)\))?"
    r"(?:\s+(?:huruf\s+([a-z])\.?))?"
    r"(?:\s+(?:Undang[- ]Undang|UU)\s+(?:Nomor\s+)?(\d+)\s+Tahun\s+(\d{4}))?",
    re.IGNORECASE,
)
PROD_STANDALONE_UU = re.compile(
    r"Undang[- ]Undang\s+(?:Nomor\s+)?(\d+)\s+Tahun\s+(\d{4})",
    re.IGNORECASE,
)


def run_prod_extract_citations(item: dict[str, Any]) -> str:
    txt = item["text"]
    w = item["work"]
    src_type = str(w.get("type_code") or "").upper()
    src_num = str(w.get("number") or "").strip().lower()
    src_yr = w.get("year")
    refs: list[dict[str, Any]] = []
    seen_raw: set[str] = set()
    seen_work: set[tuple[str, int]] = set()
    for m in PROD_CROSS_REF.finditer(txt):
        num, yr = m.group(4), m.group(5)
        if not (num and yr):
            continue
        raw = m.group(0)
        if raw in seen_raw:
            continue
        seen_raw.add(raw)
        if src_type == "UU" and num.lower() == src_num and int(yr) == src_yr:
            continue
        refs.append({
            "relation": "merujuk", "scope": None, "target_kind": "external",
            "instrument_type": "UU", "number": num, "year": int(yr), "issuer_region": None,
            "pasal": m.group(1), "ayat": m.group(2), "huruf": m.group(3), "angka": None,
            "evidence": raw,
        })
    for m in PROD_STANDALONE_UU.finditer(txt):
        num, yr = m.group(1), int(m.group(2))
        raw = m.group(0)
        if raw in seen_raw:
            continue
        seen_raw.add(raw)
        if src_type == "UU" and num.lower() == src_num and yr == src_yr:
            continue
        if (num, yr) in seen_work:
            continue
        seen_work.add((num, yr))
        refs.append({
            "relation": "merujuk", "scope": None, "target_kind": "external",
            "instrument_type": "UU", "number": num, "year": yr, "issuer_region": None,
            "pasal": None, "ayat": None, "huruf": None, "angka": None,
            "evidence": raw,
        })
    return json.dumps({"references": refs}, ensure_ascii=False)


# ---- 2. Exact replica of apps/web/src/lib/crossref.ts ----
_UU_SRC = r"Undang(?:-|\s+)Undang"
_PERPPU_SRC = rf"Peraturan\s+Pemerintah\s+Pengganti\s+{_UU_SRC}"
_WEB_FAM_SRC = (
    rf"(?:{_PERPPU_SRC}|{_UU_SRC}|Peraturan\s+Pemerintah|Peraturan\s+Presiden|"
    r"Peraturan\s+Daerah|Peraturan\s+Menteri|Peraturan\s+Mahkamah\s+Agung|"
    r"Peraturan\s+Bank\s+Indonesia|Perppu|Perpu|Permen|Keputusan\s+Presiden|"
    r"Keppres|Instruksi\s+Presiden|Inpres|Keputusan\s+Menteri|Kepmen|Perma|PBI)"
)
WEB_CROSSREF_RE = re.compile(
    r"((?:Pasal)\s+\d+[A-Za-z]?(?:\s+(?:Ayat)\s+\([0-9a-zA-Z]+\))?)"
    r"|"
    rf"((?:{_WEB_FAM_SRC})(?:\s+[A-Za-z][A-Za-z.()\/-]*)?"
    rf"(?:\s+[A-Za-z][A-Za-z.()\/-]*){{0,7}}\s+(?:(?:Nomor|No\.?)\s+)?\d+[A-Za-z]?(?:\s+Tahun\s+\d{{4}}|\s*/\s*\d{{4}}))",
    re.IGNORECASE,
)
_WEB_TYPE_MAP = [
    (re.compile(r"^Peraturan\s+Pemerintah\s+Pengganti\s+Undang", re.I), "PERPPU"),
    (re.compile(r"^Undang(?:-|\s+)Undang", re.I), "UU"),
    (re.compile(r"^Perp?pu", re.I), "PERPPU"),
    (re.compile(r"^Peraturan\s+Pemerintah", re.I), "PP"),
    (re.compile(r"^Peraturan\s+Presiden", re.I), "PERPRES"),
    (re.compile(r"^Peraturan\s+Daerah", re.I), "PERDA"),
    (re.compile(r"^(?:Peraturan\s+Menteri|Permen\b)", re.I), "PERMEN"),
    (re.compile(r"^(?:Keputusan\s+Presiden|Keppres\b)", re.I), "KEPPRES"),
    (re.compile(r"^(?:Instruksi\s+Presiden|Inpres\b)", re.I), "INPRES"),
    (re.compile(r"^(?:Keputusan\s+Menteri|Kepmen\b)", re.I), "KEPMEN"),
    (re.compile(r"^(?:Peraturan\s+Mahkamah\s+Agung|Perma\b)", re.I), "PERMA"),
    (re.compile(r"^(?:Peraturan\s+Bank\s+Indonesia|PBI\b)", re.I), "PBI"),
]


def run_prod_web_crossref(item: dict[str, Any]) -> str:
    txt = item["text"]
    refs: list[dict[str, Any]] = []
    for m in WEB_CROSSREF_RE.finditer(txt):
        pasal_m, cite_m = m.group(1), m.group(2)
        if pasal_m:
            if m.start() == 0:
                continue
            pm = re.match(r"Pasal\s+(\d+[A-Za-z]?)(?:\s+ayat\s+\(([0-9a-zA-Z]+)\))?", pasal_m, re.I)
            if pm:
                refs.append({
                    "relation": "merujuk", "scope": None, "target_kind": "self",
                    "instrument_type": None, "number": None, "year": None, "issuer_region": None,
                    "pasal": pm.group(1), "ayat": pm.group(2), "huruf": None, "angka": None,
                    "evidence": pasal_m,
                })
        elif cite_m:
            itype = None
            for rx, code in _WEB_TYPE_MAP:
                if rx.search(cite_m):
                    itype = code
                    break
            ny = re.search(r"(?:(?:Nomor|No\.?)\s+)?(\d+[A-Za-z]?)(?:\s+Tahun\s+(\d{4})|\s*/\s*(\d{4}))", cite_m, re.I)
            if itype and ny:
                yr = int(ny.group(2) or ny.group(3))
                refs.append({
                    "relation": "merujuk", "scope": None, "target_kind": "external",
                    "instrument_type": itype, "number": ny.group(1), "year": yr, "issuer_region": None,
                    "pasal": None, "ayat": None, "huruf": None, "angka": None,
                    "evidence": cite_m,
                })
    return json.dumps({"references": refs}, ensure_ascii=False)


# ---- 3. Strong non-strawman upgraded deterministic regex baseline (V3) ----
# Non-greedy issuer words stopping cleanly before Nomor / No. / Tahun / tentang / digits!
_W = r"(?:\s+(?!Nomor\b|No\.?\b|Tahun\b|tentang\b)[A-Za-z][A-Za-z,.\-/()]*)"
_OPT_RI = r"(?:\s+Republik\s+Indonesia)?"

_UPG_INSTRUMENTS = [
    (r"Undang[- ]Undang\s+Dasar(?:\s+Negara\s+Republik\s+Indonesia)?\s+Tahun\s+1945", "UUD"),
    (r"Peraturan\s+Pemerintah\s+Pengganti\s+Undang[- ]Undang" + _OPT_RI + r"|\bPerppu\b|\bPerpu\b", "PERPPU"),
    (r"Ketetapan\s+(?:Majelis\s+Permusyawaratan\s+Rakyat|MPR)" + _OPT_RI + r"|\bTap\s+MPR\b", "TAP_MPR"),
    (r"Undang[- ]Undang\s+Darurat" + _OPT_RI, "UUDRT"),
    (r"Penetapan\s+Presiden" + _OPT_RI, "PENPRES"),
    (r"Undang[- ]Undang" + _OPT_RI + r"|\bUU\b", "UU"),
    (r"Peraturan\s+Pemerintah" + _OPT_RI + r"|\bPP\b", "PP"),
    (r"Peraturan\s+Presiden" + _OPT_RI + r"|\bPerpres\b", "PERPRES"),
    (r"Peraturan\s+Otoritas\s+Jasa\s+Keuangan" + _OPT_RI + r"|\bPOJK\b", "POJK"),
    (r"Peraturan\s+Bank\s+Indonesia|\bPBI\b", "PBI"),
    (r"Peraturan\s+Mahkamah\s+Agung" + _OPT_RI + r"|\bPerma\b", "PERMA"),
    (r"Peraturan\s+Komisi\s+Pemilihan\s+Umum" + _OPT_RI + r"|\bPKPU\b", "PKPU"),
    (r"Keputusan\s+Komisi\s+Pemilihan\s+Umum" + _OPT_RI + r"|\bKepkpu\b", "KEPKPU"),
    (r"Peraturan\s+Menteri" + _W + r"{0,12}|\bPermen[a-z]*\b|\bPMK\b", "PERMEN"),
    (r"Peraturan\s+(?:Kepala\s+)?(?:Badan|Lembaga|Komisi|Perpustakaan|Arsip|Kepolisian|Kejaksaan|Ombudsman|Dewan|Pusat)" + _W + r"{0,12}|\bPerban\b|\bPerka\b", "PERBAN"),
    (r"Peraturan\s+Daerah\s+Istimewa" + _W + r"{0,6}", "PERDAIS"),
    (r"Peraturan\s+Daerah\s+Khusus" + _W + r"{0,6}", "PERDASUS"),
    (r"Peraturan\s+Daerah" + _W + r"{0,6}|\bPerda\b" + _W + r"{0,4}", "PERDA"),
    (r"Peraturan\s+Gubernur" + _W + r"{0,6}|\bPergub\b" + _W + r"{0,4}", "PERGUB"),
    (r"Peraturan\s+Bupati" + _W + r"{0,6}|\bPerbup\b" + _W + r"{0,4}", "PERBUP"),
    (r"Peraturan\s+Wali\s*kota" + _W + r"{0,6}|\bPerwali\b" + _W + r"{0,4}|\bPerwal\b" + _W + r"{0,4}", "PERWALI"),
    (r"Qanun" + _W + r"{0,5}", "QANUN"),
    (r"Keputusan\s+Presiden" + _OPT_RI + r"|\bKeppres\b", "KEPPRES"),
    (r"Instruksi\s+Presiden" + _OPT_RI + r"|\bInpres\b", "INPRES"),
    (r"Keputusan\s+Menteri" + _W + r"{0,10}|\bKepmen[a-z]*\b", "KEPMEN"),
    (r"Surat\s+Edaran" + _W + r"{0,8}", "SE"),
    (r"Staatsblad", "OTHER"),
]

_UPG_UUD_PAT = re.compile(
    r"Undang[- ]Undang\s+Dasar(?:\s+Negara\s+Republik\s+Indonesia)?\s+Tahun\s+1945",
    re.IGNORECASE,
)

# Require explicit Nomor/No. + Tahun/slash OR Staatsblad <year> Nomor <num>
_UPG_EXT_PAT = re.compile(
    r"(?P<inst>" + "|".join(f"(?:{p})" for p, _ in _UPG_INSTRUMENTS[1:]) + r")"
    r"(?:\s+(?:Nomor|No\.?)\s*(?P<num>[0-9][0-9A-Za-z./-]*)\s*(?:Tahun\s+(?P<yr1>\d{4})|/\s*(?P<yr2>\d{4}))"
    r"|\s+(?P<st_yr>1[89]\d{2})\s+(?:Nomor|No\.?)\s*(?P<st_num>[0-9][0-9A-Za-z./-]*))",
    re.IGNORECASE,
)

_TITLE_EMBED_RE = re.compile(
    r"\btentang\s+(?:penetapan|pelaksanaan|perubahan|pengesahan|pencabutan|petunjuk\s+pelaksanaan)\b[^.;\n]{0,120}$",
    re.IGNORECASE,
)


def _classify_inst(inst_text: str) -> tuple[str, str | None]:
    for pat, code in _UPG_INSTRUMENTS:
        if re.fullmatch(pat, inst_text, re.I) or re.match(pat, inst_text, re.I):
            issuer = None
            if code in ("PERMEN", "KEPMEN"):
                m = re.search(r"(Menteri\s+.+)", inst_text, re.I)
                if m:
                    issuer = re.sub(r"\s+Republik\s+Indonesia$", "", m.group(1), flags=re.I).strip()
                elif re.fullmatch(r"PMK", inst_text.strip(), re.I):
                    issuer = "Menteri Keuangan"
            elif code == "PERBAN":
                cleaned = re.sub(r"^Peraturan\s+", "", inst_text, flags=re.I).strip()
                cleaned = re.sub(r"\s+Republik\s+Indonesia$", "", cleaned, flags=re.I).strip()
                if cleaned and cleaned.lower() not in ("perban", "perka"):
                    issuer = cleaned
            elif code in ("PERDA", "PERGUB", "PERBUP", "PERWALI", "QANUN", "PERDAIS", "PERDASUS"):
                cleaned = re.sub(
                    r"^(?:Peraturan\s+(?:Daerah\s+(?:Istimewa|Khusus)?|Gubernur|Bupati|Wali\s*kota)|Perda|Pergub|Perbup|Perwali|Perwal|Qanun)\s*",
                    "",
                    inst_text,
                    flags=re.I,
                ).strip()
                if cleaned:
                    issuer = cleaned
            return code, issuer
    return "OTHER", None


def _guess_rel_scope(section: str, txt: str) -> tuple[str, str | None]:
    if section == "mengingat":
        return "dasar_hukum", None
    tl = txt.lower()
    if section == "pasal_perubahan" or re.search(r"\bdiubah\s+(?:sebagai\s+berikut|sehingga\s+berbunyi)\b", tl):
        sc = "partial" if re.search(r"\b(?:beberapa\s+ketentuan|pasal|ayat|sepanjang|sebagian|lampiran)\b", tl) else "total"
        return "mengubah", sc
    if re.search(r"\bdicabut\b", tl) and not re.search(r"\b(?:izin|sertifikat|hak|kartu|tanda|keanggotaan|status)\b[^.;\n]{0,40}\bdicabut\b", tl):
        sc = "partial" if re.search(r"\b(?:pasal|ayat|sepanjang|sebagian|beberapa\s+ketentuan|ketentuan\s+mengenai)\b", tl) else "total"
        return "mencabut", sc
    if re.search(r"\bdinyatakan\s+tidak\s+berlaku\b|\btidak\s+berlaku\b", tl) and "tetap berlaku" not in tl and not re.search(r"\bdicabut\b", tl):
        sc = "partial" if re.search(r"\b(?:pasal|ayat|sepanjang|sebagian|ketentuan\s+mengenai)\b", tl) else "total"
        return "menyatakan_tidak_berlaku", sc
    return "merujuk", None


def _expand_coord_provisions(
    phrase: str,
    default_pasal: str | None = None,
) -> list[tuple[str | None, str | None, str | None, str | None]]:
    """Expand common Indonesian coordinated lists like 'Pasal 5 ayat (1) dan ayat (2)' or 'Pasal 4 dan Pasal 6'."""
    # Case 1: explicit range "Pasal X sampai dengan Pasal Y" or "ayat (1) s.d. ayat (3)"
    rm = re.search(
        r"Pasal\s+(\d+[A-Za-z]?)\s+(?:sampai\s+dengan|s\.?/?d\.?)\s+Pasal\s+(\d+[A-Za-z]?)",
        phrase,
        re.I,
    )
    if rm:
        return [(f"{rm.group(1)}-{rm.group(2)}", None, None, None)]
    rm_a = re.search(
        r"(?:Pasal\s+(\d+[A-Za-z]?)\s+)?ayat\s+\((\d+)\)\s+(?:sampai\s+dengan|s\.?/?d\.?)\s+ayat\s+\((\d+)\)",
        phrase,
        re.I,
    )
    if rm_a:
        return [(rm_a.group(1) or default_pasal, f"{rm_a.group(2)}-{rm_a.group(3)}", None, None)]

    # Case 2: coordinated Pasal list: "Pasal 4, Pasal 5, dan Pasal 6"
    pasals = re.findall(r"Pasal\s+(\d+[A-Za-z]?)", phrase, re.I)
    ayats = re.findall(r"ayat\s+\((\d+[A-Za-z]?)\)", phrase, re.I)
    hurufs = re.findall(r"huruf\s+([a-z]\d?)\b", phrase, re.I)
    angkas = re.findall(r"angka\s+(\d+)\b", phrase, re.I)

    if len(pasals) > 1 and not ayats and not hurufs:
        return [(p, None, None, None) for p in pasals]
    if len(pasals) <= 1 and len(ayats) > 1 and not hurufs:
        p = pasals[0] if pasals else default_pasal
        return [(p, a, None, None) for a in ayats]
    if len(pasals) <= 1 and len(ayats) <= 1 and len(hurufs) > 1:
        p = pasals[0] if pasals else default_pasal
        a = ayats[0] if ayats else None
        return [(p, a, h, None) for h in hurufs]
    if len(pasals) <= 1 and len(ayats) <= 1 and len(hurufs) <= 1 and len(angkas) > 1:
        p = pasals[0] if pasals else default_pasal
        a = ayats[0] if ayats else None
        h = hurufs[0] if hurufs else None
        return [(p, a, h, ag) for ag in angkas]
    p = pasals[0] if pasals else default_pasal
    a = ayats[0] if ayats else None
    h = hurufs[0] if hurufs else None
    ag = angkas[0] if angkas else None
    if any((p, a, h, ag)):
        return [(p, a, h, ag)]
    return []


def run_upgraded_regex(item: dict[str, Any]) -> str:
    txt = item["text"]
    sec = item.get("section") or "batang_tubuh"
    cur_p = item.get("current_pasal")
    refs: list[dict[str, Any]] = []
    ext_spans: list[tuple[int, int]] = []
    default_rel, default_scope = _guess_rel_scope(sec, txt)

    # 1a. UUD 1945 explicit mentions
    for m in _UPG_UUD_PAT.finditer(txt):
        pre = txt[max(0, m.start() - 55) : m.start()]
        pm = re.search(
            r"Pasal\s+\d+[A-Za-z]?(?:\s+ayat\s+\(\d+\))?(?:\s+(?:dan|,)\s+(?:Pasal\s+\d+[A-Za-z]?|ayat\s+\(\d+\)))*\s*$",
            pre,
            re.I,
        )
        ev = ((pm.group(0) if pm else "") + m.group(0)).strip()
        provs = _expand_coord_provisions(pm.group(0)) if pm else [(None, None, None, None)]
        for p, a, h, ag in provs:
            refs.append({
                "relation": "dasar_hukum" if sec == "mengingat" else "merujuk",
                "scope": None, "target_kind": "external",
                "instrument_type": "UUD", "number": None, "year": 1945, "issuer_region": None,
                "pasal": p, "ayat": a, "huruf": h, "angka": ag, "evidence": ev,
            })
        ext_spans.append((m.start() - (len(pm.group(0)) if pm else 0), m.end()))

    # 1b. Numbered external instruments
    first_ext_emitted = False
    for m in _UPG_EXT_PAT.finditer(txt):
        inst = m.group("inst").strip()
        num = m.group("num") or m.group("st_num")
        yr = m.group("yr1") or m.group("yr2") or m.group("st_yr")
        if not (num and yr):
            continue
        # Skip embedded-in-title regulations (Rule 3)
        pre_title = txt[max(0, m.start() - 140) : m.start()]
        if _TITLE_EMBED_RE.search(pre_title):
            ext_spans.append((m.start(), m.end()))
            continue
        code, issuer = _classify_inst(inst)
        pre = txt[max(0, m.start() - 95) : m.start()]
        pm = re.search(
            r"(?:Pasal\s+\d+[A-Za-z]?(?:\s+(?:sampai\s+dengan|s\.?/?d\.?)\s+Pasal\s+\d+[A-Za-z]?)?"
            r"(?:\s+ayat\s+\(\d+\))?(?:\s+huruf\s+[a-z])?"
            r"(?:\s*(?:,|dan|atau)\s*(?:Pasal\s+\d+[A-Za-z]?|ayat\s+\(\d+\)|huruf\s+[a-z]))*)\s*(?:dari|pada|dalam)?\s*$",
            pre,
            re.I,
        )
        # In pasal_perubahan lead sentence ("Ketentuan Pasal 3 PP 17/2018 diubah..."), pasal=null per Rule 6
        if sec == "pasal_perubahan" and not first_ext_emitted:
            pm = None
        ev = ((pm.group(0) if pm else "") + m.group(0)).strip()

        rel, sc = default_rel, default_scope
        in_amend_chain = bool(re.search(r"sebagaimana\s+telah\s+(?:beberapa\s+kali\s+)?diubah", txt[max(0, m.start() - 160) : m.start()], re.I))
        if sec == "mengingat":
            rel, sc = "dasar_hukum", None
        elif in_amend_chain:
            if default_rel in ("mencabut", "menyatakan_tidak_berlaku"):
                rel, sc = default_rel, default_scope
            else:
                rel, sc = "merujuk", None
        elif sec == "pasal_perubahan" and first_ext_emitted:
            rel, sc = "merujuk", None

        provs = _expand_coord_provisions(pm.group(0)) if pm else [(None, None, None, None)]
        for p, a, h, ag in provs:
            refs.append({
                "relation": rel, "scope": sc, "target_kind": "external",
                "instrument_type": code, "number": num, "year": int(yr), "issuer_region": issuer,
                "pasal": p, "ayat": a, "huruf": h, "angka": ag, "evidence": ev,
            })
        first_ext_emitted = True
        ext_spans.append((m.start() - (len(pm.group(0)) if pm else 0), m.end()))

    def overlaps_ext(s: int, e: int) -> bool:
        return any(max(s, a) < min(e, b) for a, b in ext_spans)

    # 2. Internal Pasal / relative ayat references (skipping Mengingat and pasal_perubahan structural lines)
    if sec not in ("mengingat", "pasal_perubahan"):
        # Combined coordinated Pasal/ayat/huruf reference matcher
        pat_pasal = re.compile(
            r"(?:sebagaimana\s+dimaksud\s+(?:dalam|pada)\s+)?"
            r"Pasal\s+\d+[A-Za-z]?"
            r"(?:\s+(?:sampai\s+dengan|s\.?/?d\.?)\s+Pasal\s+\d+[A-Za-z]?)?"
            r"(?:\s+ayat\s+\(\d+\)(?:\s+(?:sampai\s+dengan|s\.?/?d\.?)\s+ayat\s+\(\d+\))?)?"
            r"(?:\s+huruf\s+[a-z]\d?(?:\s+(?:sampai\s+dengan|s\.?/?d\.?)\s+huruf\s+[a-z]\d?)?)?"
            r"(?:\s+angka\s+\d+)?"
            r"(?:\s*(?:,\s*|\s+(?:dan|atau)\s+)(?:Pasal\s+\d+[A-Za-z]?|ayat\s+\(\d+\)|huruf\s+[a-z]\d?|angka\s+\d+))*",
            re.IGNORECASE,
        )
        matched_spans: list[tuple[int, int]] = []
        for m in pat_pasal.finditer(txt):
            if m.start() < 3 or overlaps_ext(m.start(), m.end()):
                continue
            # Skip heading-like "Pasal N" at start of a line inside body
            if m.start() > 0 and txt[m.start() - 1] == "\n" and re.fullmatch(r"Pasal\s+\d+[A-Za-z]?", m.group(0).strip(), re.I):
                continue
            matched_spans.append((m.start(), m.end()))
            ev = m.group(0).strip()
            for p, a, h, ag in _expand_coord_provisions(ev):
                refs.append({
                    "relation": "merujuk", "scope": None, "target_kind": "self",
                    "instrument_type": None, "number": None, "year": None, "issuer_region": None,
                    "pasal": p, "ayat": a, "huruf": h, "angka": ag, "evidence": ev,
                })

        if cur_p:
            pat_rel = re.compile(
                r"(?:sebagaimana\s+dimaksud\s+(?:dalam|pada)\s+)ayat\s+\(\d+\)"
                r"(?:\s+(?:sampai\s+dengan|s\.?/?d\.?)\s+ayat\s+\(\d+\))?"
                r"(?:\s+huruf\s+[a-z]\d?)?(?:\s+angka\s+\d+)?"
                r"(?:\s*(?:,\s*|\s+(?:dan|atau)\s+)(?:ayat\s+\(\d+\)|huruf\s+[a-z]\d?|angka\s+\d+))*",
                re.IGNORECASE,
            )
            for m in pat_rel.finditer(txt):
                if overlaps_ext(m.start(), m.end()) or any(max(m.start(), a) < min(m.end(), b) for a, b in matched_spans):
                    continue
                ev = m.group(0).strip()
                for p, a, h, ag in _expand_coord_provisions(ev, default_pasal=cur_p):
                    refs.append({
                        "relation": "merujuk", "scope": None, "target_kind": "self",
                        "instrument_type": None, "number": None, "year": None, "issuer_region": None,
                        "pasal": p, "ayat": a, "huruf": h, "angka": ag, "evidence": ev,
                    })
    return json.dumps({"references": refs}, ensure_ascii=False)
