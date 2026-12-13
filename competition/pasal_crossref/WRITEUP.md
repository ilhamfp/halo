# PasalCrossRef V3: Grounded Indonesian Statutory Cross-References and Operative Links with a 4B Open Model

> *"We operate an Indonesian legal information platform. We took a real production data-processing problem, built a reproducible evaluation from actual legislation, and used Halo to train a small open model that measurably improves our existing infrastructure."*

**Track:** Hugging Face Post-Training (`ft-hf`) + Best Use of Firecrawl (`firecrawl`)  
**Team Lead:** `@ilhamfp` · **Platform:** [Pasal.id](https://pasal.id)  
**Released Model:** [`ilhamfp/Pasal-CrossRef-Qwen3-4B`](https://huggingface.co/ilhamfp/Pasal-CrossRef-Qwen3-4B) (`Qwen/Qwen3-4B-Instruct-2507`, Apache-2.0)  
**Datasets:** [`ilhamfp/PasalCrossRef-Train-ID`](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID) (`<=2024`) · [`ilhamfp/PasalCrossRef-Bench-2026`](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026) (487 post-cutoff 2026 items + 100 controls)  
**Interactive Explorer:** [`https://huggingface.co/spaces/ilhamfp/PasalCrossRef`](https://huggingface.co/spaces/ilhamfp/PasalCrossRef)

---

## Plain-English Overview (Start Here)

We operate **[Pasal.id](https://pasal.id)**, an Indonesian legal platform indexing **226,798 public regulations**. Indonesian laws constantly point to one another—citing constitutional authority, referencing other statutes, or repealing and amending older rules. Our legacy pattern-matching rules (regex) missed over half of valid citations, created **165 broken self-links per 1,000 articles**, and detected **zero** repeal or amendment links.

Using **White Circle Halo**, **Hugging Face Jobs** (1 GPU for 55 minutes), and **Firecrawl** (live 2026 government PDFs), we trained a small open 4B model (`Qwen3-4B-Instruct-2507`) exclusively on laws up to 2024 and evaluated it on **487 unseen 2026 articles** across 416 disjoint law families. Full-article exact match jumped from **28.8% → 85.2%** (with **0 broken self-links** across all 1,461 runs, beating open models 6–8× larger and hand-tuned regex), at **$0.07 per 1,000 articles** offline. Technical details, ablations, and exact statistical proofs follow below.

![What a legal cross-reference looks like across Pasal.id's 226,798 laws](assets/fig1_problem_pdf_web.png)

![Before vs After: Why pattern-matching regex breaks and how our 4B model fixes it](assets/fig2_regex_vs_model.png)

---

## 1. The Real Production Problem on Pasal.id

[Pasal.id](https://pasal.id) indexes **226,798** Indonesian statutory regulations across national laws (`UU`, `Perppu`, `PP`, `Perpres`), ministerial/agency rules (`Permen`, `Kepmen`, `Perban`, `POJK`, `PBI`, `PKPU`), and regional ordinances (`Perda`, `Pergub`, `Perbup`, `Perwali`, `Qanun`, `Perdasus`). Two real bottlenecks block trustworthy legal graph construction in production:

1. **Legacy regex extractors miss most cross-references and break on hard statutory syntax.** Pasal.id's batch extractor (`scripts/extract_citations.py`) only matches narrow patterns (`458.1` target-valid links/1k articles, `0.0` operative links/1k). The live web linker (`apps/web/src/lib/crossref.ts`) emits **`164.7` false self-links/1k** when a regulation cites *"Pasal 17 ayat (3) Undang-Undang Dasar..."* or quotes provisions inside an amending `Pasal I`, while still extracting **zero** operative amendment (`mengubah`), repeal (`mencabut`), or invalidation (`menyatakan_tidak_berlaku`) edges.
2. **Off-the-shelf LLMs either hallucinate or cost 5–8× too much to run across hundreds of thousands of articles.** Even schema-constrained `Qwen3-4B` (`Guided-JSON`) reaches only **28.34%** Grounded EM on 2026 legislation, and 6–8× larger open models (`Qwen3-32B` 52.69%, `Mistral-24B` 67.37%, `Gemma-4-26B` 72.16%) still fall short of production reliability while emitting 17–61 false self-links across 487 unseen 2026 articles.

Our target output for every legislative unit (`mengingat`, `batang_tubuh`, `ketentuan_penutup`, or intact amending `pasal_perubahan`) is a strict JSON object `{"references": [...]}` where every reference specifies `relation`, `scope`, `target_kind`, `instrument_type`, `number`, `year`, `issuer_region`, provision coordinates (`pasal`, `ayat`, `huruf`, `angka`), and a **verbatim contiguous `evidence` substring** verified deterministically against the input text via `check_evidence()`.

---

## 2. Zero-Leakage, Zero-Circularity V3 Data & Benchmark Architecture

Following an internal adversarial review of earlier prototypes, V3 rebuilt the entire corpus, schema, baselines, and training pipeline from first principles:

### 2.1 Explicit Prompt Specification & Clean Subtree Assembly
- **All statutory rules explicit in `SYSTEM_PROMPT`** ([schema.py](schema.py)): regional issuer prefixes, `PERBAN` agency issuers, omitting nested laws embedded inside official regulation titles (e.g., *Perppu 2/2022* inside *UU 6/2023*'s title), `mencabut` vs `menyatakan_tidak_berlaku` disambiguation, Rule-6 external rebinding of bare `Pasal`/`ayat` inside quoted amending `Pasal I` text, contiguous verbatim evidence quoting on split coordinated lists, and pre-1945 `Staatsblad` years.
- **Intact `Pasal I` subtree reconstruction** ([data_pipeline/build_corpus_v3.py](data_pipeline/build_corpus_v3.py)): Fixed Pasal.id `document_nodes` assembly so nested amended articles stay inside their parent `pasal_perubahan` unit rather than leaking as detached `batang_tubuh` rows; stripped all BSrE PDF signature footers (`0` remaining) and `"Detail Produk"` titles (`0` remaining).
- **Strict temporal & structural separation:** Training uses exclusively `<=2024` legislation; dev uses `2025`; test, reserve, and Firecrawl Live use **100% post-cutoff 2026** legislation (strictly after `Qwen3-4B-Instruct-2507`'s July 2025 cutoff). Verified **0** shared works, **0** shared law-family clusters, **0** `work_relationships` edges, and **0** 5-gram Jaccard >= 0.65 text collisions across splits and within training.

### 2.2 Firecrawl v2: Live BPK PDF 2026 Harvest + Live Portal Verification
We used **Firecrawl v2** (`~762 credits`) in two complementary ways:
1. **End-to-End Live PDF 2026 Split (`firecrawl_live_2026_gold.jsonl`, `n=48` items across 16 strictly disjoint 2026 regulations spanning 8 tiers: `1 UU`, `3 PP`, `2 Perpres`, `1 Keppres`, `2 Permen`, `2 Perban`, `1 Pergub`, `4 Perbup`):** Harvested natively via `/v2/search` + `/v2/scrape` with `parsers: ["pdf"]` directly from `peraturan.bpk.go.id` ([data_pipeline/build_firecrawl_live_2026.py](data_pipeline/build_firecrawl_live_2026.py), `~202 credits`), with **0%** Pasal.id DB text/parser ingestion and **0%** overlap with `train`/`dev`/`test`/`reserve` (after removing 2 works — `PP 30/2026` and `Perda Prov DIY 7/2026` — caught during adversarial audit; see Section 6).
2. **Live URL verification of held-out 2026 Pasal.id laws** ([verify_firecrawl.py](verify_firecrawl.py)): Verified **259/413** distinct held-out 2026 regulation URLs (`194/312` pre-OCR test [`191` distinct works / `204` items in final `test_gold`] + `65/101` reserve [`65` works / `66` items in final `reserve_gold`]; `212` direct + `47` BPK mirror; failures logged candidly: `145` `HTTP 400`, `8` `content_mismatch_http_200`, `1` `404`), giving **272** unique live-verified 2026 regulations (`318` items) across the final benchmark.

### 2.3 Zero Adjudicator Circularity (0% Gemini 4 Neon in SFT or DPO)
- **Training & DPO (`ilhamfp/PasalCrossRef-Train-ID`):** Built **100% exclusively** from three independent non-Qwen open-weight families run on HF Jobs H200 (`mistralai/Mistral-Small-3.2-24B-Instruct-2506`, `google/gemma-4-26b-a4b-it`, `openai/gpt-oss-20b` — `32,187` outputs) via strict 3-of-3 and 2-of-3 consensus plus deterministic `check_evidence()`, Rule-6 `pasal_perubahan` rebinding, and Rule-7 `mencabut`+`menyatakan_tidak_berlaku` deduplication ([data_pipeline/reconcile_v3.py](data_pipeline/reconcile_v3.py)). **Zero Gemini 4 Neon labels ever enter SFT or DPO.**
- **Independent 100-row training audit** ([results/train_v3_audit100_summary.json](results/train_v3_audit100_summary.json)): Audited 100 seeded rows of `train_v3_legal.jsonl`: `89/100` exact, `5/100` minor, `6/100` major — of which 3/6 traced to a single duplicate `mencabut`+`menyatakan_tidak_berlaku` bug (44/7,420 rows), deterministically patched via Rule-7 dedup before final V3 training (lifting 3-of-3 triple consensus from `4,629 -> 4,876` out of `7,477` clean legal units).
- **Held-out eval gold (`ilhamfp/PasalCrossRef-Bench-2026`):** Unanimous 3-of-3 consensus (`triple_consensus`, 37.8%) enters directly; all remaining items go through anonymized, shuffled blinded adjudication (`C1/C2/C3`, zero model names or vote counts) under deterministic `check_evidence()` gating (`0` evidence errors across all 699 dev/test/reserve/Firecrawl-Live items).

| Split | File | Items | Distinct Works | Distinct Families | Total Refs | Operative Refs | Intact `pasal_perubahan` w/ Quoted Refs |
|---|---|---:|---:|---:|---:|---:|---:|
| Dev (2025) | `dev_gold.jsonl` | 212 | 199 | 196 | 576 | 63 | 11 |
| **Test (2026)** | `test_gold.jsonl` | **334** | 305 | **301** | 961 | 94 | 19 |
| **Reserve (2026)** | `reserve_gold.jsonl` | **105** | 100 | **99** | 336 | 23 | 6 |
| **Firecrawl Live PDF (2026)** | `firecrawl_live_2026_gold.jsonl` | **48** | 16 | **16** | 124 | 4 | 2 |
| **Total 2026 Post-Cutoff** | — | **487** | 421 | **416** | 1,421 | 121 | 27 |

---

## 3. Experimental Iteration: Data Scaling & The Zero-Skew DPO Discovery

![How we built PasalCrossRef end to end with Halo, Hugging Face Jobs, and Firecrawl](assets/fig5_halo_pipeline.png)

All architecture, data-scale, and DPO decisions were made strictly on `dev_gold` (`n=212`, 2025) + 100 general controls without peeking at 2026 test splits ([results/dev_v3_all_candidates.json](results/dev_v3_all_candidates.json)):

| Dev Candidate (`dev_gold`, n=212, 3 seeds) | Grnd EM | Sem EM | Micro-F1 | Rep EM | Hard EM | F-Self | `fresh/tools` | Math (strict / ext) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `base_zs` (`Qwen3-4B`, 0 rows) | 29.25% | 31.60% | 46.90% | 45.83% | 15.52% | 82 | 90.0% | 0.0% / 95.0% |
| `sft_2k` (2,174 V3a rows, `lr=1e-4`) | 81.29% | 83.81% | 87.76% | 92.71% | 71.84% | 6 | 95.0% | 55.0% / 80.0% |
| `sft_5k` (5,383 V3a rows, `lr=1e-4`) | 87.26% | 90.09% | 92.41% | 93.40% | 82.18% | **0** | **100.0%** | 55.0% / 83.3% |
| `sft_full` (7,936 V3a rows, `lr=1e-4`) | 87.11% | 88.52% | 92.95% | 95.14% | 80.46% | 6 | 95.0% | 63.3% / 68.3% |
| `sft_full + skewed_dpo` (897 V3a pairs, 4.3:1 fewer-ref skew, `lr=1e-5`) | 86.95% (-0.16) | 87.89% | **90.52% (-2.43)** | 94.79% | 80.46% | 3 | 100.0% | 63.3% / 68.3% |
| `v3b_full_lr75_sft` (8,021 V3b rows, `lr=7.5e-5`) | 85.38% | 87.89% | 92.31% | 95.14% | 77.30% | 3 | 95.0% | 63.3% / 68.3% |
| `v3b_full_lr75 + zero_skew_dpo` (690 balanced pairs, `lr=4e-6`) | 86.64% (**+1.26**) | 87.74% | 93.09% (**+0.78**) | 94.79% | 79.89% (**+2.59**) | 2 | 96.7% | 61.7% / 66.7% |
| `sft_full + zero_skew_dpo` (690 balanced pairs, `lr=4e-6`) | **87.89%** (**+0.78**) | 88.84% | 93.46% (**+0.51**) | **95.83%** | 81.32% (**+0.86**) | 6 | 93.3% | 63.3% / 68.3% |
| **`sft_5k + zero_skew_dpo` (SELECTED CHAMPION RECIPE)** | **87.89%** (**+0.63**) | **89.78%** | **93.60%** (**+1.19**) | 93.75% | **83.05%** (**+0.87**) | **0** | **100.0%** | **55.0% / 83.3%** |

**Key empirical finding — Diagnosing & fixing recall-suppressing DPO skew:**
Naive 2-of-3 DPO pairing (`897` pairs) contained **457 `chosen < rejected`** pairs vs only **106 `chosen > rejected`** pairs (a 4.3:1 skew, `-173` mean chars) because dissenting annotators frequently over-emitted references. Combined with `lr=1e-5` (entropy collapsed `0.0089 -> 0.00225`), naive DPO taught the model to drop valid references and crashed Micro-F1 by **-2.43 pp**. Rebalancing DPO to **690 zero-skew pairs** (`140` recall-fixing / `410` exact equal-count [`350` semantic + `47` coord quote-contiguity + `13` Rule-6 external rebind] / `140` precision-fixing; `mean_ref_delta = +0.029`, mean length `572.5` vs `588.6` chars) at `lr=4e-6` replicated positive gains across **3/3 independent Stage-1 SFT bases** on dev (`+0.63` to `+1.26 pp` EM, `+0.51` to `+1.19 pp` F1).

We locked the dev champion recipe (`5k` clean V3b SFT `5,455` rows, `lora_r=64, 2 ep, lr=1e-4` + Stage-2 Zero-Skew DPO `690` pairs, `lora_r=32, 1 ep, lr=4e-6, beta=0.1`) and trained the released checkpoint from scratch in **one unbroken HF Jobs 1× H200 run** (`6b1e874983f78225c4a28390`, `54.7 min`, GPU reload-verified).

---

## 4. Final 2026 Post-Cutoff Results (`n = 487` / `416` Disjoint Law Families)

![Accuracy jump on unseen 2026 Indonesian regulations](assets/fig3_improvement_chart.png)

Base `Qwen3-4B-Instruct-2507` and `ilhamfp/Pasal-CrossRef-Qwen3-4B` were evaluated inside **one single matched HF Jobs 1× H200 job** (`6b1e955c83f78225c4a294bc`, 3 seeds `42/43/44`, `temperature=0.2, top_p=0.95, top_k=64, max_new_tokens=2048`), with Stage-1 SFT (`6b1e956783f78225c4a294c7`) and vLLM H200 greedy (`6b1e9595cc12545d6566a36c`) run on the exact same frozen splits ([results/final_v3_report.json](results/final_v3_report.json)):

| System | Test EM (`n=334`) | Test SemEM | Test TgtEM | Test F1 | Test Hard | Reserve EM (`n=105`) | FC Live PDF (`n=48`) | Combined 487 EM | False Self (487) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pasal.id prod `extract_citations.py` | 16.17% | 16.17% | 17.07% | 0.88% | 8.21% | 13.33% | 37.50% | 17.66% | 0 |
| Pasal.id prod `crossref.ts` | 21.86% | 21.86% | 23.95% | 13.17% | 12.31% | 20.00% | 41.67% | 23.41% | 91 |
| Untouched `Qwen3-4B` (4-shot, 3s) | 17.07% | 19.06% | 25.55% | 39.00% | 8.89% | 20.32% | 33.33% | 19.37% | 12 |
| `Qwen3-4B` Guided-JSON (3s) | 28.34% | 30.44% | 34.93% | 46.95% | 17.44% | 29.84% | 43.75% | 30.18% | 95 |
| Untouched `Qwen3-4B` (zero-shot, matched) | 28.84% | 30.64% | 35.63% | 46.43% | 16.75% | 26.98% | 45.14% | 30.05% | 87 |
| `GPT-OSS-20B` (5× larger, zs) | 45.81% | 47.90% | 52.99% | 37.63% | 29.74% | 48.57% | 58.33% | 47.64% | 2 |
| `Qwen3-32B` (8× larger same family, zs) | 52.69% | 59.28% | 61.98% | 68.63% | 41.03% | 56.19% | 60.42% | 54.21% | 49 |
| `Mistral-Small-3.2-24B` (6× larger, zs) | 67.37% | 74.25% | 76.35% | 78.73% | 56.92% | 71.43% | 77.08% | 69.20% | 61 |
| `Gemma-4-26B-A4B` (6.5× larger, zs) | 72.16% | 77.84% | 79.94% | 80.89% | 60.51% | 80.00% | 81.25% | 74.74% | 17 |
| Fixed `upgraded_regex_v3` | 72.46% | 72.46% | 74.85% | 84.96% | 60.00% | 74.29% | 79.17% | 73.51% | 0 |
| Halo Stage-1 SFT (`r=64`, 3s) | 83.63% | 87.82% | 89.42% | 90.19% | 74.70% | 92.38% | 85.42% | 85.69% | 0 |
| **Pasal-CrossRef-Qwen3-4B (SFT + Zero-Skew DPO, 3s)** | **85.23%** | **88.52%** | **89.82%** | **92.06%** | **76.92%** | **92.38%** | **85.42%** | **86.79%** | **0** |
| Pasal-CrossRef-Qwen3-4B (vLLM H200 greedy) | 85.33% | 88.62% | 90.12% | 91.88% | 77.44% | 92.38% | 85.42% | 86.86% | 0 |

### Paired 95% Law-Family Cluster Bootstrap CIs (`B = 5,000`)
- **`test_gold` (`301` families):** vs matched `base_zs` **+56.39 pp** `[+51.06, +61.49]` (`194W/140T/0L`, `p < 1e-5`); vs `Guided-JSON` **+56.89 pp** `[+51.61, +61.97]`; vs Stage-1 SFT **+1.60 pp** `[+0.40, +3.04]` (`12W/318T/4L`, `p = 0.0034`); vs `upgraded_regex_v3` **+12.77 pp** `[+8.28, +17.37]`; vs `Qwen3-32B` **+32.53 pp** `[+27.01, +37.95]`; vs `Mistral-24B` **+17.86 pp** `[+12.97, +22.73]`; vs `Gemma-4-26B` **+13.07 pp** `[+8.80, +17.44]`.
- **`reserve_gold` (`99` families):** vs `base_zs` **+65.40 pp** `[+56.41, +74.36]` (`69W/36T/0L`); vs `upgraded_regex_v3` **+18.10 pp** `[+10.58, +25.93]`; vs `Qwen3-32B` **+36.19 pp**; vs `Gemma-4-26B` **+12.38 pp**.
- **`firecrawl_live_2026` (`16` strictly disjoint live-PDF families):** vs `base_zs` **+40.28 pp** `[+24.84, +54.00]` (`21W/26T/1L`); vs `Qwen3-32B` **+25.00 pp** `[+15.22, +35.29]` (`12W/36T/0L`); vs `Mistral-24B` **+8.33 pp** `[+2.00, +16.00]` (`p = 0.0116`).
- **Combined 2026 (`416` families):** **+56.74 pp** `[+52.23, +61.04]` vs `base_zs` (`284W/202T/1L`); **+1.10 pp** `[+0.21, +2.08]` (`p = 0.0050`) vs Stage-1 SFT; **+13.28 pp** `[+9.70, +16.98]` vs fixed regex; **+12.05 pp** `[+8.75, +15.61]` vs `Gemma-4-26B`.

### Zero-Circularity Label-Source Breakdown (`test_gold`, 3 seeds)
- `triple_consensus` (`118 × 3 = 354` runs): **100.00% GrndEM / 100.00% F1** (`184/184 = 100.00%` across all three 2026 splits!).
- `blinded_adj:pick_cand` (`155 × 3 = 465` runs): **90.54% GrndEM / 93.12% SemEM / 96.95% F1**.
- `blinded_adj:custom` (`61 × 3 = 183` runs — items where **all three 20B–26B teachers scored 0% EM**): **43.17% GrndEM / 54.64% SemEM / 81.08% F1** despite 0% adjudicator labels in training!

### Per-Stratum Breakdown (`test_gold`, `n = 334`, Grounded EM%)
- `representative` (139): `45.8% ->` **96.9%** · `hard:generic_deleg` (16): `25.0% ->` **100.0%** · `hard:savings_clause` (18): `16.7% ->` **100.0%** · `hard:coord_list` (27): `32.1% ->` **90.1%** (`+7.4 pp` from Zero-Skew DPO!) · `hard:operative_repeal` (24): `25.0% ->` **80.6%** · `hard:pasal_perubahan` (15): `6.7% ->` **77.8%** (`+8.9 pp` from Zero-Skew DPO!) · `hard:range` (20): `25.0% ->` **75.0%** · `hard:tidak_berlaku_only` (17): `17.6% ->` **68.6%** · `hard:amend_chain` (19): `5.3% ->` **68.4%** · `hard:mengingat` (19): `5.3% ->` **66.7%** · `hard:pasal_perubahan_quoted_ref` (20): `0.0% ->` **41.7%** (vs `10.0%` Gemma-4-26B and `5.0%` Qwen3-32B / fixed regex).

---

## 5. Honest Offline Pasal.id Replay (`226,798` Catalog Works)

![Production impact on Pasal.id's 226,798-law catalog](assets/fig4_production_impact.png)

We replayed all 334 unseen 2026 `test_gold` units through Pasal.id's production `WorkIndex.resolve()` across **226,798 works** ([results/pasal_replay_v3_test_2026.json](results/pasal_replay_v3_test_2026.json)). Legacy relation-less extractors (`prod_extract_citations`, `prod_web_crossref`) are evaluated with `legacy_no_relation=True` so valid `Mengingat` targets are never counted as unsafe links:

| System | Tgt-Valid / 1k | Catalog Tgt / 1k | Full-Valid / 1k | Operative / 1k | Catalog Exact / 1k | Unsafe / 1k | False Self / 1k | Serving $/1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pasal.id prod `extract_citations.py` (legacy) | 458.1 | 455.1 | 15.0 | 0.0 | 15.0 | 65.9 | 0.0 | $0.0000 |
| Pasal.id prod `crossref.ts` (legacy) | 1,050.9 | 748.5 | 314.4 | 0.0 | 26.9 | 847.3 | 164.7 | $0.0000 |
| Fixed `upgraded_regex_v3` | 2,332.3 | 946.1 | 2,308.4 | 200.6 | 931.1 | 227.5 | 0.0 | $0.0000 |
| Untouched `Qwen3-4B` (zero-shot) | 1,527.0 | 658.7 | 1,413.2 | 71.9 | 604.8 | 515.0 | 15.0 | $0.0749 |
| Halo Stage-1 SFT (`r=64`) | 2,601.8 | 991.0 | 2,556.9 | 242.5 | 979.0 | 143.7 | 0.0 | $0.0694 |
| **Pasal-CrossRef-Qwen3-4B (HF H200, published)** | **2,667.7** | **1,018.0** | **2,643.7** | **245.5** | **1,006.0** | **107.8** | **0.0** | **$0.0694** |
| Pasal-CrossRef-Qwen3-4B (+ fast zero-ref router) | 2,667.7 | 1,018.0 | 2,643.7 | 245.5 | 1,006.0 | 107.8 | 0.0 | $0.0642 |
| Pasal-CrossRef-Qwen3-4B (vLLM H200 greedy) | 2,670.7 | 1,018.0 | 2,643.7 | 242.5 | 1,006.0 | 110.8 | 0.0 | $0.0694 |

On 1× H200 vLLM (`6b1e9595cc12545d6566a36c`), the model processes **18.01 articles/sec** (`495` articles in `27.49s` = `55.5s` per 1k articles = **$0.0694/1k** at $4.50/hr), matching the Halo `transformers` replay bit-for-bit (`2,643.7` full-valid, `1,006.0` catalog-exact, `0.0` false self-links).

---

## 6. General Capability Controls & Candid Limitations

- **100 General Controls (0% prompt overlap with preservation rows, 3 seeds):** `general/tools` **100.0%** (base 100.0%), `fresh/tools` **100.0%** (base 90.0%, **+10.0 pp**), `general/knowledge` **85.0%** (base 83.3%, **+1.7 pp**), `general/instructions` **66.7%** (base 40.0%, **+26.7 pp**), `general/math` **66.7% strict / 71.7% extracted** (base `0.0% / 95.0%` — eval prompts explicitly instruct *"Give only the numerical answer"*, which base violates 100% of the time with CoT while our model complies strictly without scratchpad tokens).
- **Remaining errors (`test_gold` seed 42: `48/334` misses, `0` duplicate `mencabut`+`tidber`):** `31` missed/extra target (concentrated in `hard:pasal_perubahan_quoted_ref` and long 15+ ref lists), `10` verbatim evidence-quote shortenings (`SemEM 88.52%` vs `GrndEM 85.23%`), `5` relation-only, `1` issuer-only, `1` invalid JSON.
- **Live-harvest parser audit fix:** During final adversarial auditing of `firecrawl_live_2026`, our initial `build_firecrawl_live_2026.py:infer_work_meta()` regex was caught scanning into `Mengingat` and mis-tagging 13/16 kept regulations' `work.type_code` as `UU`/`PP` (which also let 2 overlapping works — `PP 30/2026` in `reserve_gold` and `Perda Prov DIY 7/2026` in `test_gold` — bypass deduplication). Both overlapping works (8 items) were removed (leaving 48 strictly disjoint items across 16 regulations spanning 8 tiers), `infer_work_meta()` was fixed to prioritize BPK URL slugs, and accurate `actual_type_code` / `actual_title_id` fields are stored alongside frozen prompt headers (0 gold-label collisions verified).
- **Evaluation limitation:** Independent human Indonesian lawyer inter-annotator agreement has not yet been completed; we provide per-`label_source` breakdowns and a stratified 40-item blind human spot-audit sheet for owner verification.

---

## 7. Platforms Used & Reproducibility

- **Hugging Face Jobs (1× H200 — 100% of V3 GPU compute):** `28` completed jobs, `693.5 GPU min` (~`$52.02` @ `$4.50/hr`; full receipt ledger in [results/v3_hf_jobs_cost_ledger.json](results/v3_hf_jobs_cost_ledger.json)).
- **Firecrawl v2 (partner track, ~762 credits):** Native PDF harvesting of live 2026 regulations directly from `peraturan.bpk.go.id` (`202` credits; `16` strictly disjoint regulations across 8 tiers -> `48` items after audit overlap removal) + live URL verification of `413` held-out 2026 laws (`560` credits; `259/413` verified = `191` test works + `65` reserve works in final gold).
- **Prior exploratory compute (not claimed in `partner_tracks`):** Earlier V1/V2 experiments used Modal (~`$34.78`) before V3 migrated 100% of execution onto HF Jobs H200.

All scripts (`train.sh`, `evaluate.sh`, `recipe_sft.yaml`, `recipe_dpo.yaml`, `data_pipeline/`, `controls/`) are self-contained inside `competition/pasal_crossref/` and verify dataset SHA-256 digests automatically before running.
