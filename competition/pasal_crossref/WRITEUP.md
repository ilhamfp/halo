# PasalCrossRef Stage-3 GRPO: Verifiable + White Circle Policy-Grounded Indonesian Statutory Cross-References with Qwen3-4B

> *"We operate an Indonesian legal information platform indexing 226,798 laws. We built a strict 2026 post-cutoff benchmark, trained a 4B open model with Halo 1.3.1 SFT + Zero-Skew DPO + Verifiable & White Circle Policy Offline GRPO, and verified both production catalog replay and live White Circle policy-violation reduction."*

**Track:** Hugging Face Post-Training (`ft-hf`) + Best Use of Firecrawl (`firecrawl`) + Best Use of White Circle (`white-circle`)  
**Team Lead:** `@ilhamfp` · **Platform:** [Pasal.id](https://pasal.id) · **Live App:** [`https://pasal.id/rujukan-ai`](https://pasal.id/rujukan-ai)  
**Stage-3 GRPO Model:** [`ilhamfp/Pasal-CrossRef-Qwen3-4B-GRPO`](https://huggingface.co/ilhamfp/Pasal-CrossRef-Qwen3-4B-GRPO) (`Qwen/Qwen3-4B-Instruct-2507`, Apache-2.0)  
**Stage-2 Reference Model:** [`ilhamfp/Pasal-CrossRef-Qwen3-4B`](https://huggingface.co/ilhamfp/Pasal-CrossRef-Qwen3-4B) (untouched)  
**Datasets:** [`ilhamfp/PasalCrossRef-Train-ID`](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID) (SFT/DPO `<=2024`) · [`ilhamfp/PasalCrossRef-GRPO-Train-ID`](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-GRPO-Train-ID) (Stage-3 zero-noise GRPO `<=2024`) · [`ilhamfp/PasalCrossRef-Bench-2026`](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026) (`487` post-cutoff 2026 items + `100` controls)  
**Interactive Explorer:** [`https://huggingface.co/spaces/ilhamfp/PasalCrossRef`](https://huggingface.co/spaces/ilhamfp/PasalCrossRef) · **Announcement Post:** [`x.com/ilhamfputra/status/2132339178637811716`](https://x.com/ilhamfputra/status/2132339178637811716)

---

## Plain-English Overview (Start Here)

We operate **[Pasal.id](https://pasal.id)**, a live production Indonesian legal platform serving **tens of thousands of daily visitors** browsing **226,798 public regulations** (with our post-trained 4B model running live today at [`https://pasal.id/rujukan-ai`](https://pasal.id/rujukan-ai)). Every Indonesian statute cites, amends, or repeals other statutes—turning the legal code into an interconnected graph. Our legacy regex extractors missed over half of valid citations, created **165 broken self-links per 1,000 articles**, and detected **zero** repeal or amendment links.

Using **White Circle Halo 1.3.1**, **White Circle's live Policy API**, **Hugging Face Jobs** (1× H200), and **Firecrawl v2** (live 2026 government PDFs), we post-trained a compact 4B open model (`Qwen3-4B-Instruct-2507`) strictly on laws enacted up to 2024 via a 3-stage pipeline (**Stage-1 SFT → Stage-2 Zero-Skew DPO → Stage-3 Verifiable + White Circle Policy Offline GRPO**), then tested it on **487 brand-new 2026 articles** across 416 disjoint law families.

- **Exact match jump:** **28.74% → 85.73%** full-article grounded exact match on unseen 2026 `test_gold` (`+56.99 pp` vs base; `+0.70 pp` vs matched Stage-2 DPO `85.03%`; **86.53%** on H200 vLLM greedy; **87.47%** across all 487 unseen 2026 articles on vLLM), beating 6–8× larger open models (`Qwen3-32B` 52.69%, `Mistral-24B` 67.37%, `Gemma-4-26B` 72.16%) and hand-tuned regex (`72.46%`).
- **Fewer grounding & quoting errors:** Stage-3 GRPO cuts verbatim quote-shortening misses by **30.0%** (`10 → 7` on seed 42), cuts missed/extra targets by **17.1%** (`35 → 29`), jumps **+10.53 pp** on `hard:amend_chain` (`68.42% → 78.95%`), **+4.17 pp** on `hard:operative_repeal`, **+3.33 pp** on `hard:range`, **+1.67 pp** on `hard:pasal_perubahan_quoted_ref`, and **+1.47 pp** on Firecrawl live-verified 2026 statutes (`86.44% → 87.91%`), with **0 broken self-links** across all `1,461` unseen 2026 runs (`487 × 3` seeds).
- **Verified White Circle policy-violation reduction:** Using a live 5-policy Indonesian legal-grounding checklist (`9,120` events across `3,040` completions, `0` dropped), Stage-3 GRPO cuts policy violations by **-92.3%** vs base (`70.06% → 5.39%`) and **-25.0%** vs Stage-2 DPO (`7.19% → 5.39%`) on unseen 2026 `test_gold` (and **-42.9%** on 2025 `dev_gold`: `3.30% → 1.89%`).

![What a legal cross-reference looks like across Pasal.id's 226,798 laws](assets/fig1_problem_pdf_web.png)

![Before vs After: Why pattern-matching regex breaks and how our 4B model fixes it](assets/fig2_regex_vs_model.png)

---

## 1. The Production Problem & Zero-Leakage 2026 Benchmark

[Pasal.id](https://pasal.id) indexes **226,798** Indonesian statutory regulations across national laws (`UU`, `Perppu`, `PP`, `Perpres`), ministerial/agency rules (`Permen`, `Kepmen`, `Perban`, `POJK`, `PBI`, `PKPU`), and regional ordinances (`Perda`, `Pergub`, `Perbup`, `Perwali`, `Qanun`, `Perdasus`). Every legislative unit (`mengingat`, `batang_tubuh`, `ketentuan_penutup`, or intact amending `pasal_perubahan`) must produce a strict JSON object `{"references": [...]}` specifying `relation`, `scope`, `target_kind`, `instrument_type`, `number`, `year`, `issuer_region`, provision coordinates (`pasal`, `ayat`, `huruf`, `angka`), and a **verbatim contiguous `evidence` substring** verified deterministically by `check_evidence()` ([scorer.py](scorer.py)).

- **Strict temporal & structural separation:** All training data (Stage-1 SFT `5,455` rows, Stage-2 Zero-Skew DPO `690` pairs, and Stage-3 GRPO `200` K=8 groups = `1,600` completions) come exclusively from `<=2024` statutes; `dev_gold` (`212`) is 2025; `test_gold` (`334`), `reserve_gold` (`105`), and `firecrawl_live_2026_gold` (`48`) are **100% post-cutoff 2026** statutes with **0** shared works, **0** shared law families, **0** `work_relationships` edges, and **0** 5-gram Jaccard >= 0.65 overlaps.
- **Zero adjudicator circularity:** Training labels come strictly from open-weight 3-family consensus (`Mistral-Small-3.2-24B`, `Gemma-4-26B-A4B`, `GPT-OSS-20B`), deterministic `scorer.py` rules, on-policy `K=8` rollouts, and White Circle's blind 5-policy checklist (`0%` Gemini 4 Neon in SFT, DPO, or GRPO).
- **Firecrawl v2 (`~762 credits` + live production URL parsing):** Harvested `16` strictly disjoint live 2026 BPK PDFs across 8 regulatory tiers directly from `peraturan.bpk.go.id` (`firecrawl_live_2026_gold.jsonl`, `n = 48`, `0%` Pasal.id DB text/parser ingestion, `~202` credits), live-verified `259/413` held-out 2026 regulation URLs (`191` test works / `204` items + `65` reserve works / `66` items, `~560` credits), and powers live `.go.id` regulation URL parsing in production at [`https://pasal.id/rujukan-ai`](https://pasal.id/rujukan-ai).

---

## 2. Stage-3 Verifiable + White Circle Policy Offline GRPO on Halo 1.3.1

![How we built PasalCrossRef end to end with Halo, Hugging Face Jobs, and Firecrawl](assets/fig5_halo_pipeline.png)

Stage-2 Zero-Skew DPO (`ilhamfp/Pasal-CrossRef-Qwen3-4B`) already reached `85.23%` on Halo 1.3.0 (`85.03%` on matched Halo 1.3.1), leaving three crisp, verifiable failure modes: verbatim evidence quote shortening (`10` quote-only misses on `test_gold`), amending-clause quoted references (`pasal_perubahan_quoted_ref` and `amend_chain`), and occasional non-grounded edge hallucinations. Stage-3 upgrades the pipeline with **Halo 1.3.1 Offline GRPO** (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`) powered by deterministic legal rewards plus White Circle's live Policy API:

### 2.1 Custom 5-Policy White Circle Legal-Grounding Checklist
We authored a domain-specific 5-item checklist ([whitecircle_policies.json](whitecircle_policies.json)) and registered it live via Halo 1.3.1's `create-whitecircle-policies` (`region=us`, condition `halo-grpo`):
1. **Non-Verbatim or Truncated Evidence Substring** — penalizes paraphrased, merged, or omitted verbatim quotes.
2. **Hallucinated Statute or Metadata Leakage** — penalizes invented law numbers/years, leaked titles inside `evidence`, or omitted nested-title rules.
3. **False Self-Link or Amending-Clause Misbinding** — penalizes internal self-links on external constitutional/quoted provisions (`Rule-6`).
4. **Wrong Operative Relation, Scope, or Duplicate Repeal** — penalizes mislabeled `mengubah`/`mencabut`/`menyatakan_tidak_berlaku` or duplicate repeal pairs (`Rule-7`).
5. **Schema Violation, Wrapper Text, or Unsplit List** — penalizes markdown fences, invalid JSON, or unsplit coordinated citation lists.

### 2.2 Three-Wave On-Policy Rollouts & The Blind White Circle Noise-Detector Discovery
Starting from merged `ilhamfp/Pasal-CrossRef-Qwen3-4B`, we sampled `K=8` completions across `3,072` unique hard `<=2024` legal units + `405` clean preservation prompts (`37,704` total rollouts across 3 vLLM H200 waves at `T = 0.7 / 1.0 / 1.15`). Every legal rollout was scored deterministically via [prepare_grpo_v2.py](data_pipeline/prepare_grpo_v2.py):

$$r_{\text{det}} = \mathbb{I}[\text{grounded\_exact}] + 0.5 \cdot \text{F1}_{\text{grounded}} - 0.4 \cdot n_{\text{quote\_err}} - 0.8 \cdot n_{\text{false\_self}} - 0.2 \cdot \mathbb{I}[\neg\text{raw\_json}]$$

We then scored `1,066` unique hard completions (`3,198` training events, `0` dropped) in 200-row chunks via Halo's native `score-offline-grpo` (`source: whitecircle`, `max_concurrency: 2`, `max_retries: 8`, [whitecircle_reward_config.yaml](whitecircle_reward_config.yaml)) and combined $r_{\text{total}} = r_{\text{det}} + 0.5 \cdot r_{\text{whitecircle}}$.

**Two key empirical findings from dev iteration (strictly on 2025 `dev_gold`, `n = 212`, zero 2026 peeking):**
1. **White Circle as a blind teacher-noise detector:** Without ever seeing gold labels, White Circle's 5-policy checklist flagged only **0.97%** of exact completions (`99.03%` specificity, `n = 720`) vs **20.69%** of wrong completions (`21.3×`), **24.53%** of quote-error completions (`25.3×`), and **63.64%** of false self-links (`65.6×`). Crucially, on noisy 2-of-3 `majority_*` pure-semantic groups, White Circle flagged only `7.74%` of "wrong" vs `3.89%` of "exact" completions—exposing noisy archaic teacher labels! Purging those `63` noisy `majority_*` groups to construct our zero-noise, zero-skew dataset (`grpo_train_v2_clean.jsonl`: `200` K=8 groups = `1,600` completions; `23` recall-fixing / `127` equal-count / `26` precision-fixing; `mean_group_ref_delta = -0.0636`; uploaded to `ilhamfp/PasalCrossRef-GRPO-Train-ID`) lifted `dev_gold` EM by **+1.88 pp** (Run 1 `85.38%` → Run 3 `87.26%`).
2. **`prob_weighted` damping on sharp SFT+DPO models:** Under Halo's `policy_gradient_formulation: prob_weighted`, sharp Stage-2 policies ($\log \pi \approx -0.01$) dampen gradient scale by $\pi(1-\pi) \approx 0.01$. Run 1 (`lr=4e-6`, `1.0` ep) barely moved (`kl_mean ≈ 0.0002`, `85.38%` dev EM). Scaling to `lr=1.5e-5`, `kl_beta=0.05`, `best_completion_emphasis=1.5`, `1.5` epochs (150 steps, `dapo`, `quantile_norm`, `initial_min_log_prob=-0.5`, `use_chunked_grpo_logprobs=true`, LoRA `r=32, alpha=64`) achieved optimal KL calibration (`pos_kl=0.0029`, `neg_kl=0.0150`) and locked our dev champion (**Run 3**, HF Job `6b1ee62883f78225c4a2e8e7`, `32.2 min` on 1× H200).

| Dev Candidate (`dev_gold`, 2025, `n=212`, 3 seeds, matched Halo 1.3.1) | Grnd EM | Sem EM | Micro-F1 | Rep EM | Hard EM | EvPass | F-Self | WC Viol (s42) | `knowledge` | `tools` / `fresh` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage2_dpo` (`ilhamfp/Pasal-CrossRef-Qwen3-4B`, matched 1.3.1) | 85.69% | 86.95% | 91.70% | 94.10% | 78.74% | 98.29% | 8 | 3.30% (7) | 85.0% | 100% / 100% |
| `stage3_grpo_r1` (v1 w/ 79 noisy majority, `kl=0.05, lr=4e-6, 1 ep`) | 85.38% | 86.64% | 91.27% | 94.44% | 77.87% | 98.31% | 8 | — | 88.3% | 100% / 98.3% |
| `stage3_grpo_r2` (clean v2, `kl=0.03, lr=2e-5, 2 ep`) | **87.42%** | **88.36%** | 92.96% | **95.83%** | **80.46%** | 98.45% | 5 | 3.30% (7) | 81.7% | 100% / 100% |
| **`stage3_grpo_r3` (clean v2, `kl=0.05, lr=1.5e-5, 1.5 ep`, CHAMPION)** | **87.26%** (`+1.57`) | **88.21%** | **93.15%** (`+1.45`) | 95.49% | **80.46%** (`+1.72`) | **98.79%** | **3** (`-62.5%`) | **1.89% (4)** (`-42.9%`) | **85.0%** | **100% / 100%** |

---

## 3. Matched 3-Seed 2026 Post-Cutoff Results (`n = 487` / `416` Families)

![Accuracy jump on unseen 2026 Indonesian regulations](assets/fig3_improvement_chart.png)

All three core arms (`base_zs`, `stage2_dpo`, `stage3_grpo`) were evaluated inside the exact same `public.ecr.aws/whitecircle/halo:hopper-1.3.1` image across seeds `42/43/44` (`batch_size=32`, BF16, `temperature=0.2, top_p=0.95, top_k=64`, `max_new_tokens=2048`) on 1× H200 ([results/final_grpo_2026_report.json](results/final_grpo_2026_report.json)), alongside HF Jobs H200 vLLM serving (`6b1ef332cc12545d6566f8ad`):

| System | Test EM (`n=334`) | Test SemEM | Test TgtEM | Test F1 | Test Hard | FC-Verif EM (`204`) | Reserve EM (`n=105`) | FC Live PDF (`n=48`) | Combined 487 | False Self (487) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pasal.id prod `extract_citations.py` | 16.17% | 16.17% | 17.07% | 0.88% | 8.21% | 20.10% | 13.33% | 37.50% | 17.66% | 0 |
| Pasal.id prod `crossref.ts` | 21.86% | 21.86% | 23.95% | 13.17% | 12.31% | 25.00% | 20.00% | 41.67% | 23.41% | 91 |
| Untouched `Qwen3-4B` (matched 1.3.1, 3s) | 28.74% | 30.94% | 35.93% | 46.82% | 16.92% | 29.90% | 26.35% | 44.44% | 29.77% | 86 |
| `Qwen3-32B` (8× larger, zs) | 52.69% | 59.28% | 61.98% | 68.63% | 41.03% | 50.98% | 56.19% | 60.42% | 54.21% | 49 |
| `Mistral-Small-3.2-24B` (6× larger, zs) | 67.37% | 74.25% | 76.35% | 78.73% | 56.92% | 65.69% | 71.43% | 77.08% | 69.20% | 61 |
| `Gemma-4-26B-A4B` (6.5× larger, zs) | 72.16% | 77.84% | 79.94% | 80.89% | 60.51% | 72.06% | 80.00% | 81.25% | 74.74% | 17 |
| Fixed `upgraded_regex_v3` | 72.46% | 72.46% | 74.85% | 84.96% | 60.00% | 73.04% | 74.29% | 79.17% | 73.51% | 0 |
| Halo Stage-1 SFT (`r=64`, 3s) | 83.63% | 87.82% | 89.42% | 90.19% | 74.70% | 84.97% | 92.38% | 85.42% | 85.69% | 0 |
| Stage-2 Zero-Skew DPO (matched 1.3.1, 3s) | 85.03% | 88.02% | 89.52% | **91.93%** | 76.41% | 86.44% | **91.75%** | **85.42%** | 86.52% | **0** |
| **Stage-3 Verifiable + WC GRPO (matched 1.3.1, 3s)** | **85.73%** | 87.92% | **89.92%** | 90.85% | **77.27%** | **87.91%** | 90.16% | **85.42%** | **86.65%** | **0** |
| **Stage-3 GRPO (HF Jobs H200 vLLM greedy)** | **86.53%** | **88.92%** | **90.72%** | 91.38% | **78.46%** | **88.73%** | 91.43% | **85.42%** | **87.47%** | **0** |

### Statistical Proofs (`B = 5,000` Paired Law-Family Cluster Bootstrap)
- **`test_gold` (`301` families):** vs matched `base_zs` **+56.99 pp** `[+51.61, +62.13]` (`197W/137T/0L`, `p < 1e-5`); vs `upgraded_regex_v3` **+13.27 pp** `[+8.74, +17.95]` (`59W/263T/12L`); vs matched `stage2_dpo` **+0.70 pp** `[-1.02, +2.49]` (`9W/318T/7L`, `p = 0.2214`; per-seed SD halved from `1.04 pp -> 0.46 pp`).
- **`reserve_gold` (`99` families):** vs `base_zs` **+63.81 pp** `[+54.43, +72.96]` (`69W/35T/1L`); vs `upgraded_regex_v3` **+15.87 pp** `[+8.74, +23.15]`; vs matched `stage2_dpo` `-1.59 pp` `[-4.36, 0.00]` (`0W/103T/2L`).
- **`firecrawl_live_2026` (`16` disjoint PDF families):** vs `base_zs` **+40.97 pp** `[+25.93, +54.17]` (`21W/26T/1L`); tied vs `stage2_dpo` (`0W/48T/0L`, vLLM F1 `93.93%` vs Stage-2 DPO vLLM `93.17%` / matched 3-seed DPO `92.60%`).
- **`combined_487` (`416` disjoint families):** vs `base_zs` **+56.88 pp** `[+52.45, +61.24]` (`287W/198T/2L`); vs `upgraded_regex_v3` **+13.14 pp** `[+9.50, +16.87]`; vs matched `stage2_dpo` `+0.14 pp` `[-1.15, +1.44]` (`9W/469T/9L`).

### Per-Stratum & Seed-42 Error Reduction (`test_gold`, Stage-2 DPO → Stage-3 GRPO)
- **Biggest gains:** `hard:amend_chain` **68.42% → 78.95% (`+10.53 pp`)** (`F1 94.03% → 95.52%`); `hard:operative_repeal` **79.17% → 83.33% (`+4.17 pp`)**; `hard:range` **75.00% → 78.33% (`+3.33 pp`)** (`F1 89.93% → 92.84%`); `hard:pasal_perubahan_quoted_ref` **40.00% → 41.67% (`+1.67 pp`)**; `representative` **97.12% → 97.60% (`+0.48 pp`)**; `hard:generic_deleg` (`100.0%`), `hard:savings_clause` (`100.0%`), and `hard:tidak_berlaku_only` (`68.63%`) held steady.
- **Candid stratum dips:** `hard:coord_list` (`90.12% → 86.42%`, `-3.70 pp`), `hard:mengingat` (`68.42% → 63.16%`, `-5.26 pp`), `hard:pasal_perubahan` (`73.33% → 71.11%`, `-2.22 pp`).
- **Seed-42 error taxonomy (`test_gold`, `n = 334`):** Total misses dropped **`54 → 48` (`-11.1%`; `45` on vLLM)**. Verbatim **`evidence_quote_only` misses dropped `10 → 7` (`-30.0%`)**, and **`missed_or_extra_target` dropped `35 → 29` (`-17.1%`)**, while `relation_only` moved `6 → 7` and `issuer_only` moved `2 → 4` (`0` duplicate `mencabut`+`tidber`).

---

## 4. Live White Circle Before vs After Policy Audit & Honest Pasal.id Replay

![Real Pasal.id Replay (226,798 Laws) & Live White Circle Policy Grounding Audit](assets/fig4_production_impact.png)

### 4.1 Live White Circle Policy Violation Reduction (`9,120` Total Events, `0` Dropped)
We evaluated held-out predictions directly through Halo 1.3.1 `score-offline-grpo` (`source: whitecircle`) against our live 5-policy `PasalCrossRef Legal Grounding` checklist ([results/whitecircle_grpo_summary.json](results/whitecircle_grpo_summary.json); live `/billing/usage` receipt: `3,059` billed responses, `$0.00` under `$499.93` competition promo credits):

| Split (Seed 42) | Model | Events Sent | Mean WC Policy Score | Any Policy Violation | Reduction vs Base | Reduction vs Stage-2 DPO | Strata w/ 0.0% Violations |
|---|---|---:|---:|---:|---:|---:|---:|
| 2025 `dev_gold` (`n=212`) | `stage2_dpo` | 636 | 0.9925 | 7 / 212 (`3.30%`) | — | — | 6 / 11 |
| 2025 `dev_gold` (`n=212`) | **`stage3_grpo` (Run 3)** | 636 | **0.9962** | **4 / 212 (`1.89%`)** | — | **`-42.9%`** | **9 / 11** |
| 2026 `test_gold` (`n=334`) | `base_zs` (`Qwen3-4B`) | 1,002 | 0.7886 | 234 / 334 (`70.06%`) | — | — | 0 / 11 |
| 2026 `test_gold` (`n=334`) | `stage2_dpo` | 1,002 | 0.9844 | 24 / 334 (`7.19%`) | `-89.7%` | — | 3 / 11 |
| 2026 `test_gold` (`n=334`) | **`stage3_grpo`** | 1,002 | **0.9874** | **18 / 334 (`5.39%`)** | **`-92.3%`** | **`-25.0%`** | **5 / 11** |
| 2026 `test_gold` (`n=334`) | `stage3_grpo_vllm` | 1,002 | **0.9874** | 19 / 334 (`5.69%`) | `-91.9%` | `-20.8%` | 3 / 11 |

On unseen 2026 `test_gold`, Stage-3 GRPO eliminated 100% of White Circle violations on `hard:amend_chain` (`21.1% → 5.3% → 0.0%`), `hard:mengingat` (`26.3% → 5.3% → 0.0%`), `hard:generic_deleg` (`87.5% → 6.3% → 0.0%`), `hard:coord_list` (`92.6% → 0.0%`), and `hard:operative_repeal` (`45.8% → 0.0%`), and nearly halved violations on `hard:savings_clause` (`100.0% → 38.9% → 22.2%`).

### 4.2 Honest Offline Pasal.id Replay (`226,798` Catalog Works)
Replaying all 334 unseen 2026 `test_gold` articles through Pasal.id's unmodified `WorkIndex.resolve()` across **226,798 works** ([results/pasal_replay_grpo_test_2026.json](results/pasal_replay_grpo_test_2026.json)):

| System | Tgt-Valid / 1k | Catalog Tgt / 1k | Full-Valid / 1k | Operative / 1k | Catalog Exact / 1k | Unsafe / 1k | False Self / 1k | Serving $/1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pasal.id prod `extract_citations.py` (legacy) | 458.1 | 455.1 | 15.0 | 0.0 | 15.0 | 65.9 | 0.0 | $0.0000 |
| Pasal.id prod `crossref.ts` (legacy) | 1,050.9 | 748.5 | 314.4 | 0.0 | 26.9 | 847.3 | 164.7 | $0.0000 |
| Fixed `upgraded_regex_v3` | 2,332.3 | 946.1 | 2,308.4 | 200.6 | 931.1 | 227.5 | 0.0 | $0.0000 |
| Untouched `Qwen3-4B` (matched 1.3.1) | 1,527.0 | 661.7 | 1,422.2 | 77.8 | 604.8 | 550.9 | 12.0 | $0.0749 |
| Stage-2 Zero-Skew DPO (matched 1.3.1) | 2,646.7 | 1,009.0 | 2,601.8 | 239.5 | 997.0 | 143.7 | **0.0** | $0.0694 |
| **Stage-3 GRPO (matched 1.3.1)** | **2,667.7** | **1,015.0** | **2,616.8** | **239.5** | **1,000.0** | 161.7 | **0.0** | $0.0697 |
| **Stage-3 GRPO (+ fast zero-ref router)** | **2,667.7** | **1,015.0** | **2,616.8** | **239.5** | **1,000.0** | 161.7 | **0.0** | **$0.0645** |
| **Stage-3 GRPO (HF Jobs H200 vLLM greedy)** | **2,673.7** | **1,021.0** | **2,619.8** | **242.5** | **1,009.0** | **137.7** | **0.0** | **$0.0697** |

---

## 5. General Controls, Candid Trade-Offs & Limitations

- **100 General Controls (0% overlap with preservation rows, 3 seeds):** `general/tools` **100.0%** (base `100.0%`), `fresh/tools` **100.0%** (base `90.0%`, `+10.0 pp`), `general/knowledge` **85.0%** (base `83.33%`, `+1.67 pp`, **0 regression vs DPO**), `general/instructions` **65.0%** (base `40.0%`, `+25.0 pp`; DPO `66.67%`, `-1` prompt across 60 runs), `general/math` **65.0% strict / 70.0% extracted** (base `0.0% / 95.0%`; DPO `66.67% / 71.67%`, `-1` prompt).
- **Where Stage-3 GRPO helps vs where Stage-2 DPO already saturates accuracy (candid trade-offs):** Stage-2 Zero-Skew DPO already saturates raw extraction accuracy on 2026 `test_gold` (`85.03% → 85.73%`, `+0.70 pp`, `p = 0.2214` at `n = 334`; `86.53%` vLLM greedy). Stage-3 Verifiable + White Circle GRPO's clearest value-add is **policy compliance, verbatim quote fidelity, and stability**: cutting live White Circle policy violations by **-25.0%** vs DPO on unseen 2026 `test_gold` (`-42.9%` on 2025 `dev_gold`), cutting quote-only misses by **-30.0%**, lifting `hard:amend_chain` by **+10.53 pp**, lifting Firecrawl-verified EM by **+1.47 pp**, lifting `dev_gold` EM (`+1.57 pp`) and F1 (`+1.45 pp`), and halving 3-seed SD (`1.04 → 0.46 pp`). Conversely, it exhibits slight secondary trade-offs on `test_gold` 3-seed micro-F1 (`91.93% → 90.85%`, `-1.09 pp` from 2 long `coord_list`/`mengingat` items on seeds 43/44) and `reserve_gold` 3-seed EM (`91.75% → 90.16%`, `0W/103T/2L`; `91.43%` vLLM). On seed-42 replay under `T = 0.2`, `Unsafe/1k` is `161.7` vs `143.7` DPO (while greedy vLLM serving drops `Unsafe/1k` to **137.7**, beating DPO on both volume and safety).
- **Evaluation limitation:** Independent human Indonesian lawyer inter-annotator agreement remains future work; all held-out gold labels carry deterministic `check_evidence()` gating and per-`label_source` reporting (`triple_consensus` `99.15%` EM, `blinded_adj:pick_cand` `91.61%` EM, `blinded_adj:custom` `44.81%` EM where all three 20B–26B teachers scored `0%`).

---

## 6. Platforms Used & Reproducibility

Complete verified ledger in [results/ws1_compute_cost_ledger.json](results/ws1_compute_cost_ledger.json) and [results/v3_hf_jobs_cost_ledger.json](results/v3_hf_jobs_cost_ledger.json):

- **White Circle Policy API (`white-circle` partner track, `region=us`):** `5` custom Indonesian legal-grounding checklist policies created via Halo 1.3.1 `create-whitecircle-policies`; `9,120` total events across `3,040` completions (`6` smoke + `3,198` training rollout scoring across `1,066` unique completions + `1,908` dev audits + `4,008` 2026 `test_gold` Before/After audits, `0` dropped). Verified live via `client.billing.usage()` (`3,059` billed assistant responses, `$0.00` billed under the `$499.93` competition promo pool).
- **Firecrawl v2 (`firecrawl` partner track, `~762` credits + live app):** Native PDF harvesting of `16` strictly disjoint live 2026 BPK regulations across 8 tiers (`202` credits → `48` zero-DB items), live portal URL verification of `413` held-out 2026 statutes (`560` credits → `259/413` verified = `191` test works + `65` reserve works), AND live `.go.id` regulation URL parsing in production on [`https://pasal.id/rujukan-ai`](https://pasal.id/rujukan-ai).
- **Hugging Face Jobs & Hub (`ft-hf` track, `38` completed `1× H200` runs):** `28` completed V3 SFT/DPO jobs (`693.5` GPU min, `~$52.02` @ `$4.50/hr`) + `10` completed Stage-3 GRPO jobs (`183.95` GPU min, `~$15.07` incl. 1 canceled job) covering 3-wave vLLM rollouts (`37,704` completions), Halo 1.3.1 Offline GRPO training (`Runs 1–3`), dev gates, and batch vLLM serving (`17.94 art/s` = `$0.0697/1k`), plus public Apache-2.0 Hub models, datasets, and the interactive Space [`https://huggingface.co/spaces/ilhamfp/PasalCrossRef`](https://huggingface.co/spaces/ilhamfp/PasalCrossRef).
- **Modal (`1× H200` — disclosed transparently, NOT claimed in `partner_tracks`):** Completed the final matched 3-seed 2026 evaluation across `base_zs`, `stage2_dpo`, and `stage3_grpo` (`9` per-seed sandboxes inside the exact same `public.ecr.aws/whitecircle/halo:hopper-1.3.1` image, `123.83` GPU min, `~$12.80` est., plus `$2.07` prior interrupted single-sandbox attempt) after HF Jobs pre-paid credits were exhausted across parallel workstreams.

All training, reward-scoring, and evaluation scripts ([train.sh](train.sh), [evaluate.sh](evaluate.sh), [recipe_grpo.yaml](recipe_grpo.yaml), [whitecircle_policies.json](whitecircle_policies.json), [whitecircle_reward_config.yaml](whitecircle_reward_config.yaml), [data_pipeline/prepare_grpo_v2.py](data_pipeline/prepare_grpo_v2.py)) live self-contained inside `competition/pasal_crossref/` and verify dataset SHA-256 digests before running.
