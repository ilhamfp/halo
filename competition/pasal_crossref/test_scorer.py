"""Unit tests for PasalCrossRef V3 scorer, baselines, replay, and evidence gates."""
import json
import unittest

import sys
from pathlib import Path
_DIR = str(Path(__file__).resolve().parent)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from baselines import run_prod_extract_citations, run_upgraded_regex
from pasal_replay import replay_predictions
from scorer import aggregate_scores, canonical_tuple, check_evidence, paired_family_bootstrap_ci, score_item


class TestScorer(unittest.TestCase):
    def setUp(self) -> None:
        self.item = {
            "id": "t1",
            "family_id": "uu-2026-1",
            "current_pasal": "14",
            "text": (
                "Ketentuan sebagaimana dimaksud pada ayat (1) huruf a dan huruf b dilaksanakan sesuai "
                "Peraturan Pemerintah Nomor 35 Tahun 2021 tentang Perjanjian Kerja Waktu Tertentu."
            ),
            "references": [
                {
                    "relation": "merujuk", "scope": None, "target_kind": "self",
                    "instrument_type": None, "number": None, "year": None, "issuer_region": None,
                    "pasal": "14", "ayat": "1", "huruf": "a", "angka": None,
                    "evidence": "sebagaimana dimaksud pada ayat (1) huruf a",
                },
                {
                    "relation": "merujuk", "scope": None, "target_kind": "self",
                    "instrument_type": None, "number": None, "year": None, "issuer_region": None,
                    "pasal": "14", "ayat": "1", "huruf": "b", "angka": None,
                    "evidence": "ayat (1) huruf a dan huruf b",
                },
                {
                    "relation": "merujuk", "scope": None, "target_kind": "external",
                    "instrument_type": "PP", "number": "35", "year": 2021, "issuer_region": None,
                    "pasal": None, "ayat": None, "huruf": None, "angka": None,
                    "evidence": "Peraturan Pemerintah Nomor 35 Tahun 2021",
                },
            ],
        }

    def test_order_invariance_and_markdown_fence(self) -> None:
        reordered = list(reversed(self.item["references"]))
        raw = "```json\n" + json.dumps({"references": reordered}) + "\n```"
        res = score_item(self.item, raw)
        self.assertFalse(res["raw_json_valid"])
        self.assertTrue(res["parsed_json_valid"])
        self.assertTrue(res["grounded_exact"])
        self.assertTrue(res["semantic_exact"])

    def test_malformed_json_fails(self) -> None:
        res = score_item(self.item, "{not valid json")
        self.assertFalse(res["parsed_json_valid"])
        self.assertFalse(res["grounded_exact"])
        self.assertEqual(res["fn_grounded"], 3)

    def test_omitted_element_fails(self) -> None:
        partial = {"references": self.item["references"][:2]}
        res = score_item(self.item, json.dumps(partial))
        self.assertFalse(res["grounded_exact"])
        self.assertEqual(res["tp_grounded"], 2)
        self.assertEqual(res["fn_grounded"], 1)

    def test_invented_evidence_fails_grounded_only(self) -> None:
        bad = [dict(r) for r in self.item["references"]]
        bad[2]["evidence"] = "Peraturan Pemerintah Nomor 35 Tahun 2021 yang diubah"
        res = score_item(self.item, json.dumps({"references": bad}))
        self.assertTrue(res["semantic_exact"])
        self.assertFalse(res["grounded_exact"])
        self.assertIn("evidence_not_in_text", res["gate_failures"])

    def test_wrong_field_binding_number_not_in_evidence(self) -> None:
        bad = [dict(r) for r in self.item["references"]]
        bad[2]["number"] = "3"
        res = score_item(self.item, json.dumps({"references": bad}))
        self.assertFalse(res["grounded_exact"])
        self.assertIn("number_not_in_evidence", res["gate_failures"])

    def test_false_self_link_detected(self) -> None:
        item = {
            "id": "t2",
            "family_id": "uu-2026-2",
            "current_pasal": "5",
            "text": "Sesuai Pasal 28D ayat (1) Undang-Undang Dasar Negara Republik Indonesia Tahun 1945.",
            "references": [{
                "relation": "merujuk", "scope": None, "target_kind": "external",
                "instrument_type": "UUD", "number": None, "year": 1945, "issuer_region": None,
                "pasal": "28D", "ayat": "1", "huruf": None, "angka": None,
                "evidence": "Pasal 28D ayat (1) Undang-Undang Dasar Negara Republik Indonesia Tahun 1945",
            }],
        }
        wrong_pred = {"references": [{
            "relation": "merujuk", "scope": None, "target_kind": "self",
            "instrument_type": None, "number": None, "year": None, "issuer_region": None,
            "pasal": "28D", "ayat": "1", "huruf": None, "angka": None,
            "evidence": "Pasal 28D ayat (1)",
        }]}
        res = score_item(item, json.dumps(wrong_pred))
        self.assertEqual(res["false_self_links"], 1)
        self.assertFalse(res["grounded_exact"])

    def test_equivalent_issuer_and_type_aliases(self) -> None:
        r1 = {"relation": "merujuk", "scope": None, "target_kind": "external",
              "instrument_type": "PMK", "number": "05", "year": 2024, "issuer_region": "Kementerian Keuangan",
              "pasal": "Pasal 3", "ayat": "(2)", "huruf": "a.", "angka": None}
        r2 = {"relation": "merujuk", "scope": None, "target_kind": "external",
              "instrument_type": "PERMEN", "number": "5", "year": 2024, "issuer_region": "Menteri Keuangan",
              "pasal": "3", "ayat": "2", "huruf": "a", "angka": None}
        self.assertEqual(canonical_tuple(r1), canonical_tuple(r2))

    def test_v3_symmetric_regional_and_perban_issuer_norm(self) -> None:
        a = {"relation": "merujuk", "scope": None, "target_kind": "external",
             "instrument_type": "PERBUP", "number": "10", "year": 2023, "issuer_region": "Kabupaten Brebes"}
        b = {"relation": "merujuk", "scope": None, "target_kind": "external",
             "instrument_type": "PERBUP", "number": "10", "year": 2023, "issuer_region": "Brebes"}
        self.assertEqual(canonical_tuple(a), canonical_tuple(b))
        c = {"relation": "merujuk", "scope": None, "target_kind": "external",
             "instrument_type": "PERWALI", "number": "9", "year": 2022, "issuer_region": "Kota Kediri"}
        d = {"relation": "merujuk", "scope": None, "target_kind": "external",
             "instrument_type": "PERWALI", "number": "9", "year": 2022, "issuer_region": "Kediri"}
        self.assertEqual(canonical_tuple(c), canonical_tuple(d))
        e = {"relation": "merujuk", "scope": None, "target_kind": "external",
             "instrument_type": "PERBAN", "number": "7", "year": 2020, "issuer_region": "Peraturan Perpustakaan Nasional"}
        f = {"relation": "merujuk", "scope": None, "target_kind": "external",
             "instrument_type": "PERBAN", "number": "7", "year": 2020, "issuer_region": "Perpustakaan Nasional"}
        self.assertEqual(canonical_tuple(e), canonical_tuple(f))

    def test_v3_pre_1945_staatsblad_passes(self) -> None:
        txt = "Mengingat: 2. Staatsblad 1872 Nomor 166 tentang Instruksi untuk Balai-Balai Harta Peninggalan;"
        ref = {
            "relation": "dasar_hukum", "scope": None, "target_kind": "external",
            "instrument_type": "OTHER", "number": "166", "year": 1872, "issuer_region": None,
            "pasal": None, "ayat": None, "huruf": None, "angka": None,
            "evidence": "Staatsblad 1872 Nomor 166",
        }
        self.assertEqual(check_evidence(ref, txt, section="mengingat"), [])
        self.assertEqual(canonical_tuple(ref)[5], 1872)

    def test_v3_upgraded_regex_parses_permen_perban_perbup_and_coords(self) -> None:
        item = {
            "section": "mengingat",
            "current_pasal": None,
            "text": (
                "Mengingat: 1. Peraturan Menteri Dalam Negeri Nomor 7 Tahun 2023; "
                "2. Peraturan Badan Pengawas Obat dan Makanan Nomor 11 Tahun 2024; "
                "3. Peraturan Bupati Brebes Nomor 4 Tahun 2022."
            ),
        }
        pred = json.loads(run_upgraded_regex(item))["references"]
        types = {(r["instrument_type"], r["number"], r["year"]) for r in pred}
        self.assertIn(("PERMEN", "7", 2023), types)
        self.assertIn(("PERBAN", "11", 2024), types)
        self.assertIn(("PERBUP", "4", 2022), types)

    def test_v3_honest_legacy_replay_does_not_flag_mengingat_uu_as_unsafe(self) -> None:
        item = {
            "id": "m1",
            "family_id": "f1",
            "section": "mengingat",
            "current_pasal": None,
            "work": {"id": 1, "type_code": "PP", "number": "10", "year": 2026},
            "text": "Mengingat: 1. Undang-Undang Nomor 23 Tahun 2014 tentang Pemerintahan Daerah;",
            "references": [{
                "relation": "dasar_hukum", "scope": None, "target_kind": "external",
                "instrument_type": "UU", "number": "23", "year": 2014, "issuer_region": None,
                "pasal": None, "ayat": None, "huruf": None, "angka": None,
                "evidence": "Undang-Undang Nomor 23 Tahun 2014",
            }],
        }
        raw = run_prod_extract_citations(item)
        rep = replay_predictions([item], {"m1": raw}, legacy_no_relation=True)
        self.assertEqual(rep["raw_counts"].get("target_valid_links", 0), 1)
        self.assertEqual(rep["raw_counts"].get("unsafe_wrong_links", 0), 0)

    def test_bootstrap_ci_family_grouped(self) -> None:
        base = [{"family_id": f"f{i}", "grounded_exact": i < 5} for i in range(10)]
        cand = [{"family_id": f"f{i}", "grounded_exact": i < 9} for i in range(10)]
        ci = paired_family_bootstrap_ci(base, cand, n_boot=2000, seed=7)
        self.assertAlmostEqual(ci["diff_pp"], 40.0)
        self.assertGreater(ci["ci95_lo_pp"], 0.0)
        self.assertEqual(ci["family_wins"], 4)


if __name__ == "__main__":
    unittest.main()
