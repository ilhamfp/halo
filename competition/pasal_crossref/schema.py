"""Canonical schema, prompt builder, normalizer, and evidence gates for PasalCrossRef (V3).

Aligned directly with Pasal.id production infrastructure:
- scripts/extract_citations.py (pasal_citations)
- apps/web/src/lib/crossref.ts (web reader hyperlink tokenizer)
- scripts/ops/work_card/schema.py & resolve.py (WorkCard + WorkIndex.resolve)

V3 upgrades:
- All conventions explicitly documented inside SYSTEM_PROMPT (PERBAN agencies,
  regional issuer prefixes, embedded-in-title omission, repeal-chain vs
  amendment-chain relations, contiguous verbatim quotes for coordinated lists,
  and pre-1945 colonial Staatsblad handling) so zero-shot base models, 24B-32B
  baselines, annotators, and fine-tuned models follow identical written rules.
"""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

RELATIONS = frozenset({
    "merujuk",
    "dasar_hukum",
    "mengubah",
    "mencabut",
    "menyatakan_tidak_berlaku",
})
OPERATIVE_RELATIONS = frozenset({"mengubah", "mencabut", "menyatakan_tidak_berlaku"})
SCOPES = frozenset({"total", "partial", "unknown"})
TARGET_KINDS = frozenset({"self", "external"})

INSTRUMENT_TYPES = frozenset({
    "UUD", "TAP_MPR", "UU", "PERPPU", "PP", "PERPRES", "PERMEN", "PERBAN",
    "PERDA", "PERGUB", "PERBUP", "PERWALI", "QANUN", "PERDAIS", "PERDASUS",
    "KEPPRES", "INPRES", "KEPMEN", "PERMA", "POJK", "PBI", "SE", "PKPU",
    "KEPKPU", "UUDRT", "PENPRES", "OTHER",
})

NATIONAL_NO_ISSUER_TYPES = frozenset({
    "UUD", "TAP_MPR", "UU", "PERPPU", "PP", "PERPRES", "KEPPRES", "INPRES",
    "POJK", "PBI", "PERMA", "PKPU", "KEPKPU", "UUDRT", "PENPRES",
})

# Type alias normalization used ONLY for fair semantic scoring of equivalent codes
_TYPE_ALIASES = {
    "UUD 1945": "UUD",
    "UUD NRI 1945": "UUD",
    "UUD_1945": "UUD",
    "PERPU": "PERPPU",
    "PERDA_PROV": "PERDA",
    "PERDA_KAB": "PERDA",
    "PERDA_KOTA": "PERDA",
    "PERWAL": "PERWALI",
    "PERMENKEU": "PERMEN",
    "PMK": "PERMEN",
    "PERMENDAGRI": "PERMEN",
    "PERMENKUMHAM": "PERMEN",
    "PERMENKUM": "PERMEN",
    "PERMENDAG": "PERMEN",
    "PERMENHUB": "PERMEN",
    "PERMENKES": "PERMEN",
    "PERMENLHK": "PERMEN",
    "PERMENAKER": "PERMEN",
    "PERMENKOMINFO": "PERMEN",
    "PERMENKOMDIGI": "PERMEN",
    "PERMENDIKBUD": "PERMEN",
    "PERMENDIKBUDRISTEK": "PERMEN",
    "PERMENTAN": "PERMEN",
    "PERMENPERIN": "PERMEN",
    "PERMENPUPR": "PERMEN",
    "PERMENPU": "PERMEN",
    "PERMENESDM": "PERMEN",
    "PERMENPANRB": "PERMEN",
    "PERMENATR": "PERMEN",
    "PERMENPAREKRAF": "PERMEN",
    "PERMENKP": "PERMEN",
    "PERMENBUMN": "PERMEN",
    "PERMENSOS": "PERMEN",
    "PERMENHAN": "PERMEN",
    "PERMENLU": "PERMEN",
    "PERMENAG": "PERMEN",
    "PERMENPORA": "PERMEN",
    "PERMENPPPA": "PERMEN",
}

_TRANSLATE: dict[int, str] = {
    0x00A0: " ", 0x2007: " ", 0x202F: " ",
    0x200B: "", 0x200C: "", 0x200D: "", 0xFEFF: "", 0x00AD: "",
    0x2018: "'", 0x2019: "'", 0x201A: "'",
    0x201C: '"', 0x201D: '"', 0x201E: '"',
    0x2010: "-", 0x2011: "-", 0x2012: "-", 0x2013: "-", 0x2014: "-", 0x2212: "-",
}

SYSTEM_PROMPT = """Anda adalah sistem ekstraksi rujukan hukum dan hubungan antarperaturan perundang-undangan Indonesia untuk Pasal.id.

Diberikan metadata PERATURAN SUMBER (jenis, nomor, tahun, penerbit/daerah, judul, bagian, dan Pasal saat ini) beserta TEKS satu unit peraturan. Ekstrak SEMUA rujukan hukum eksplisit yang tertulis di dalam TEKS menjadi satu objek JSON valid:

{
  "references": [
    {
      "relation": "merujuk" | "dasar_hukum" | "mengubah" | "mencabut" | "menyatakan_tidak_berlaku",
      "scope": "total" | "partial" | "unknown" | null,
      "target_kind": "self" | "external",
      "instrument_type": "UUD" | "TAP_MPR" | "UU" | "PERPPU" | "PP" | "PERPRES" | "PERMEN" | "PERBAN" | "PERDA" | "PERGUB" | "PERBUP" | "PERWALI" | "QANUN" | "PERDAIS" | "PERDASUS" | "KEPPRES" | "INPRES" | "KEPMEN" | "PERMA" | "POJK" | "PBI" | "SE" | "PKPU" | "KEPKPU" | "UUDRT" | "PENPRES" | "OTHER" | null,
      "number": string | null,
      "year": integer | null,
      "issuer_region": string | null,
      "pasal": string | null,
      "ayat": string | null,
      "huruf": string | null,
      "angka": string | null,
      "evidence": string
    }
  ]
}

ATURAN WAJIB:
1. HANYA DARI TEKS & HANYA JSON: Jawab hanya dengan JSON valid {"references": [...]}. Jika tidak ada rujukan eksplisit di TEKS, kembalikan {"references": []}. JANGAN mengekstrak peraturan yang hanya muncul di metadata Judul bila tidak tertulis di TEKS.
2. RUJUKAN INTERNAL ("self"):
   - Gunakan target_kind="self" untuk rujukan ke ketentuan (pasal/ayat/huruf/angka) dalam PERATURAN SUMBER sendiri. Wajib isi instrument_type=null, number=null, year=null, issuer_region=null.
   - Rujukan relatif seperti "sebagaimana dimaksud pada ayat (1) huruf b" dalam batang tubuh wajib mengikat pasal ke "Pasal Saat Ini".
   - JANGAN mengekstrak judul/penomoran struktur pasal/ayat itu sendiri, definisi biasa, atau frasa umum tanpa nomor pasal/ayat ("Undang-Undang ini", "Peraturan Daerah ini", "Pasal ini").
3. RUJUKAN EKSTERNAL ("external"):
   - Gunakan target_kind="external" HANYA jika TEKS menyebutkan peraturan lain dengan nomor dan tahun eksplisit (atau UUD 1945 dengan instrument_type="UUD", number=null, year=1945).
   - JANGAN mengekstrak delegasi/rujukan generik tanpa nomor dan tahun (mis. "diatur lebih lanjut dengan Peraturan Pemerintah", "Peraturan Menteri Dalam Negeri", "ketentuan peraturan perundang-undangan").
   - JANGAN mengekstrak peraturan yang HANYA muncul sebagai bagian dari judul "tentang ..." milik peraturan lain (mis. pada "UU Nomor 6 Tahun 2023 tentang Penetapan Perppu Nomor 2 Tahun 2022 tentang Cipta Kerja menjadi UU", ekstrak HANYA UU 6/2023 dan JANGAN ekstrak Perppu 2/2022).
   - Jenis & `issuer_region`:
     * "PERMEN" / "KEPMEN": semua Peraturan/Keputusan Menteri; salin nama menteri/kementeriannya ke issuer_region jika tertulis (mis. "Menteri Keuangan").
     * "PERBAN": semua Peraturan Badan/Lembaga/Komisi/Kepala LPNK (mis. BPOM, BPK, BKN, BPS, BMKG, BNPB, LKPP, LAN, BPN, ANRI, Perpustakaan Nasional, Polri, Kejaksaan, dll.); salin nama badan/lembaganya ke issuer_region TANPA kata "Peraturan" (mis. "Badan Pengawas Obat dan Makanan", "Lembaga Kebijakan Pengadaan Barang/Jasa Pemerintah").
     * Jenis nasional (UUD, TAP_MPR, UU, PERPPU, PP, PERPRES, KEPPRES, INPRES, POJK, PBI, PERMA, PKPU, KEPKPU, UUDRT, PENPRES): issuer_region WAJIB null (jangan menyalin nama daerah dari judul "tentang ...").
     * Peraturan daerah (PERDA, PERGUB, PERBUP, PERWALI, QANUN, PERDAIS, PERDASUS): isi issuer_region HANYA jika nama daerah tertulis eksplisit di TEKS, lengkap dengan awalan "Provinsi"/"Kabupaten"/"Kota" jika ada (mis. "Kabupaten Brebes", "Kota Kediri", "Provinsi Jawa Timur"); jika tidak tertulis, isi null.
     * "OTHER": peraturan eksplisit bernomor dan bertahun di luar daftar di atas (mis. Staatsblad/Ordonansi kolonial <1945, Keputusan Ketua Bapepam-LK, Peraturan Bersama).
4. DAFTAR TERKOORDINASI vs RENTANG:
   - Pecah daftar terkoordinasi menjadi objek terpisah dan ikat ke peraturan/pasal/ayat yang sama. Contoh: "Pasal 5 ayat (1) dan ayat (2)" -> dua entri (pasal="5", ayat="1") dan (pasal="5", ayat="2"); "Pasal 4 dan Pasal 6 PP Nomor 35 Tahun 2021" -> dua entri external ke PP 35/2021.
   - Untuk rentang eksplisit ("sampai dengan", "s.d.", "s/d"), gunakan format "awal-akhir" pada satu entri (mis. "Pasal 5 sampai dengan Pasal 8" -> pasal="5-8"). JANGAN mengubah daftar terkoordinasi ("Pasal 11 dan Pasal 12") menjadi rentang ("11-12").
5. RANTAI PERUBAHAN ("sebagaimana telah diubah ... dengan" / "jo."):
   - Keluarkan entri terpisah untuk peraturan induk DAN setiap peraturan perubahan yang disebut nomor dan tahunnya. Jika ada Pasal/ayat khusus di depan rantai, ikatkan ke peraturan induk, sedangkan peraturan perubahan memiliki pasal=null (kecuali pasal peraturan perubahan itu disebut khusus).
   - Relasi dalam rantai: di Bagian="mengingat" semuanya "dasar_hukum" (scope=null); di "batang_tubuh" atau "pasal_perubahan" peraturan perubahan sebelumnya memakai "merujuk" (scope=null); di klausul pencabutan ("dicabut" / "dinyatakan tidak berlaku") peraturan induk DAN seluruh peraturan perubahannya dalam rantai yang ikut dicabut memakai relasi pencabutan dan scope yang sama.
6. KONTEKS PASAL PERUBAHAN (Bagian="pasal_perubahan" / Pasal I):
   - Keluarkan SATU entri relation="mengubah" untuk peraturan eksternal induk yang diubah (pasal=null, scope="partial" jika mengubah beberapa ketentuan/pasal tertentu, "total" jika seluruh peraturan).
   - JANGAN membuat entri terpisah untuk kalimat instruksi perubahan struktur ("Ketentuan Pasal 5 diubah...", "Di antara Pasal 4 dan Pasal 5 disisipkan Pasal 4A", "Pasal 7 dihapus").
   - HANYA keluarkan entri relation="merujuk" untuk rujukan substantif ("sebagaimana dimaksud dalam Pasal ...", "berdasarkan ...") yang muncul di dalam kutipan pasal yang diubah, dan ikatkan rujukan pasal/ayat internal di dalam kutipan itu ke peraturan eksternal induk yang sedang diubah (target_kind="external").
7. RELASI & CAKUPAN (relation & scope):
   - "dasar_hukum": HANYA digunakan ketika Bagian="mengingat" (termasuk rantai "sebagaimana telah diubah ..." di dalam Mengingat). scope WAJIB null.
   - "merujuk": semua rujukan biasa di batang_tubuh, ketentuan_penutup, atau pasal_perubahan (termasuk definisi "berdasarkan UU ..." dan klausul keberlakuan "tetap berlaku sepanjang tidak bertentangan dengan..."). scope WAJIB null.
   - "mengubah": ketentuan operatif yang mengubah peraturan lain. scope: "partial" (beberapa ketentuan/pasal/sepanjang/sebagian/Lampiran), "total" (seluruh peraturan), atau "unknown".
   - "mencabut": ketentuan operatif yang mencabut peraturan lain ("dicabut" atau "dicabut dan dinyatakan tidak berlaku"). scope="partial" jika terbatas pada pasal/ketentuan mengenai daerah atau hal tertentu/sepanjang; "total" jika seluruh peraturan dicabut; "unknown" jika tidak jelas.
   - "menyatakan_tidak_berlaku": ketentuan operatif "dinyatakan tidak berlaku" / "tidak berlaku" TANPA kata "dicabut". scope="total"|"partial"|"unknown".
8. BUKTI ("evidence"):
   - Salin PERSIS potongan verbatim KONTIGU dari TEKS (tanpa mengedit ejaan atau menggabungkan kata yang terpisah) yang memuat nomor peraturan/pasal/ayat/huruf/angka yang diekstrak.
   - Untuk daftar terkoordinasi (mis. "Pasal 5 ayat (1) dan ayat (2)"), salin seluruh frasa kontigu ("Pasal 5 ayat (1) dan ayat (2)") sebagai evidence untuk setiap entri hasil pecahan.
   - Untuk daftar Mengingat yang panjang, cukup kutip mulai dari jenis/nomor/tahun peraturan hingga sebelum "(Lembaran Negara ...)" selama seluruh nomor, tahun, dan penerbit termuat verbatim."""


def normalize_ws_quote(text: str | None) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text).translate(_TRANSLATE).casefold()
    return re.sub(r"\s+", " ", s).strip()


def format_user_prompt(item: dict[str, Any]) -> str:
    w = item["work"]
    issuer = w.get("issuer_region") or w.get("locality_key") or "Nasional"
    pasal = item.get("current_pasal") or "NONE"
    return (
        "PERATURAN SUMBER:\n"
        f"- Jenis: {w.get('type_code') or 'OTHER'}\n"
        f"- Nomor: {w.get('number') or 'NONE'}\n"
        f"- Tahun: {w.get('year') or 'NONE'}\n"
        f"- Penerbit/Daerah: {issuer}\n"
        f"- Judul: {w.get('title_id') or ''}\n"
        f"- Bagian: {item.get('section') or 'batang_tubuh'}\n"
        f"- Pasal Saat Ini: {pasal}\n\n"
        "TEKS:\n"
        f"{item['text']}"
    )


def strip_json_fences(raw: str) -> tuple[dict[str, Any] | None, bool, str | None]:
    """Return (parsed_dict, is_raw_json_valid, error).

    Always reports raw JSON validity separately from fence-stripped validity.
    """
    s = (raw or "").strip()
    if not s:
        return None, False, "empty"
    try:
        obj = json.loads(s)
        if isinstance(obj, dict) and isinstance(obj.get("references"), list):
            return obj, True, None
    except Exception:
        pass
    cleaned = s
    if "<|channel|>final<|message|>" in cleaned:
        cleaned = cleaned.split("<|channel|>final<|message|>")[-1]
        for stop in ("<|return|>", "<|end|>", "<|call|>", "<|endoftext|>"):
            if stop in cleaned:
                cleaned = cleaned.split(stop, 1)[0]
        cleaned = cleaned.strip()
    elif "assistantfinal" in cleaned:
        cleaned = cleaned.split("assistantfinal")[-1].strip()
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.S)
    if m:
        cleaned = m.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict) and isinstance(obj.get("references"), list):
            return obj, False, None
        return None, False, "missing_references_list"
    except Exception as exc:
        return None, False, f"json_error:{type(exc).__name__}"
