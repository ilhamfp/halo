# PasalCrossRef-Ministral: Grounded Indonesian Statutory Cross-References and Operative Links with Ministral-3-14B & OpenRouter

**Team lead:** `@ilhamfp` · **Track:** `ft-mistral` (`partner_tracks: [openrouter]`) · **Branch:** `pasal-mistral-crossref` · **Platform:** [Pasal.id](https://pasal.id)  
**Ministral Space & 487-Law Explorer:** https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Ministral  
**Flagship Multi-Model Explorer:** https://huggingface.co/spaces/ilhamfp/PasalCrossRef · **Live Demo:** https://pasal.id/rujukan-ai  
**Released Compact LoRA Adapter (Apache-2.0, `488 MB` BF16):** https://huggingface.co/ilhamfp/Pasal-CrossRef-Ministral-3-14B  
**X Launch Post:** https://x.com/ilhamfputra/status/2132339178637811716  
**Frozen Datasets:** [PasalCrossRef-Train-ID](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID) (laws `<= 2024`) · [PasalCrossRef-Bench-2026](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026) (unseen 2026 laws)

---

## Plain-English Overview (Start Here)

Every Indonesian statute—from national Acts (`UU`) and Government Regulations (`PP`) down to Ministerial (`Permen`) and Regional (`Perda`/`Perbup`) decrees—constantly points to, amends, or repeals other statutes. We operate **[Pasal.id](https://pasal.id)**, a live production Indonesian legal platform serving **tens of thousands of daily visitors** browsing **226,798 public regulations**. Turning statutory cross-references into trustworthy clickable links (and warning readers when a clause has been amended or repealed) is the core graph problem of Indonesian legal search.

![What a legal cross-reference looks like across Pasal.id's 226,798 laws](assets/fig1_problem_pdf_web.png)

Pattern-matching rules (regex) break down on real statutory prose: they fail to tell whether *"Pasal 12 ayat (2)"* inside a quoted amendment refers to the parent statute or the amended law (**164.7 broken self-links per 1,000 articles** in Pasal.id's web regex), cannot expand coordinated lists or article ranges, and recover **0.0** operative repeal or amendment links per 1,000 articles.

![Why regex breaks on Indonesian statutory cross-references vs a grounded fine-tuned model](assets/fig2_regex_vs_model.png)

In this workstream (`ft-mistral` + `openrouter`), we post-trained **`mistralai/Ministral-3-14B-Instruct-2512-BF16`** using **White Circle Halo 1.3.1** (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`) strictly on laws enacted `<= 2024`, enforced zero leakage onto **487 brand-new 2026 articles** across **416 unseen law families**, and ran a fully receipt-logged **OpenRouter** Frontier comparison (`2,485` verified HTTP 200 requests, `$8.1836` USD) spanning **5 cross-family models across 4 labs** plus an exhaustive `anthropic/claude-sonnet-4.6` error audit of all `50/50` residual misses.

**Headline takeaway:** A compact `488 MB` BF16 LoRA adapter (`r=64`, `560` strictly `language_model` tensors, `0` Pixtral vision keys) raises unseen 2026 full-article grounded exact match from **54.59%** to **88.92%** (`+34.33 pp`, CI `[+29.41, +39.34]`, `133W/198T/3L`), reaches **92.06%** on `reserve_gold`, **89.58%** on raw live government BPK PDFs, and **89.66%** combined across all 487 unseen articles (`94.55%` test micro-F1, `95.19%` combined F1, **0 broken self-links** across `1,461` runs, **#1 combined 487** across all evaluated models)—beating all **4 tested commercial/frontier APIs on OpenRouter** (`Claude Haiku 4.5`, `GPT-4.1`, `Mistral-Large-2512` 675B, `DeepSeek-V3.2` 685B) by **`+16.17` to `+25.15 pp`** and hosted `Ministral-14B` by **`+35.93 pp`** on `test_gold`.

![Accuracy jump on unseen 2026 Indonesian regulations vs local base and 5 OpenRouter Frontier models](assets/fig3_improvement_chart.png)

---

## 1. The Real Production Problem & Frozen Zero-Leakage V3 Benchmark

Our task maps `(parent_regulation_metadata, article_text)` to a strict JSON object `{ "citations": [...] }` where every predicted link carries:
- `relation`: `merujuk` (references), `dasar_hukum` (legal basis / *Mengingat*), `mengubah` (amends), `mencabut` (repeals), `menyatakan_tidak_berlaku` (declares invalid), plus `scope` (`total` / `partial` / `null`);
- `target_kind`: `self` (internal provision) or `external` (external statute), with normalized `instrument_type`, `number`, `year`, `issuer_region`, `pasal`, `ayat`, `huruf`, `angka`;
- `evidence`: an **exact verbatim substring quote** copied from the input article text, enforced by a deterministic verification gate (`scorer.py`) that checks substring membership, presence of cited numbers/years/articles inside the quote, and legal-hierarchy validity before publishing.

### Frozen V3 Dataset Splits & Exact SHA-256 Hashes

All datasets are frozen on Hugging Face Hub with **strict temporal (`<= 2024` train / `2025` dev / `2026` test) and law-family isolation** (`0` shared law families between train, dev, and 2026 splits; `0` missing system prompts):

| Dataset / Split | Repo | Rows | Disjoint Families | Role | SHA-256 (prefix) |
|---|---|---:|---:|---|---|
| `train_v3_5k.jsonl` | `ilhamfp/PasalCrossRef-Train-ID` | 5,455 | <= 2024 | Stage-1 SFT (`0%` proprietary labels) | `665f32bb82921b2d...` |
| `dpo_pairs_v3.jsonl` | `ilhamfp/PasalCrossRef-Train-ID` | 690 | <= 2024 | Stage-2 Balanced DPO ablation | `5a1216baa1e1dc62...` |
| `dev_gold.jsonl` | `ilhamfp/PasalCrossRef-Bench-2026` | 212 | 196 (2025) | Gate-1 checkpoint selection (touched before test) | `3d476fdd...` |
| `test_gold.jsonl` | `ilhamfp/PasalCrossRef-Bench-2026` | 334 | 301 (2026) | Primary held-out 2026 benchmark (`139` rep + `195` hard) | `9f4f0b3f...` |
| `reserve_gold.jsonl` | `ilhamfp/PasalCrossRef-Bench-2026` | 105 | 99 (2026) | Secondary unseen 2026 generalization holdout | `ff087c56...` |
| `firecrawl_live_2026_gold.jsonl` | `ilhamfp/PasalCrossRef-Bench-2026` | 48 | 16 (2026) | Raw `peraturan.bpk.go.id` PDFs across 8 regulatory tiers (`0%` Pasal.id parser) | `97c41bc8...` |
| `control_prompts.jsonl` | `ilhamfp/PasalCrossRef-Bench-2026` | 100 | N/A | Non-legal capability regression controls (5 categories × 20) | `1bba3d86...` |

### Provenance Transparency Note
`ilhamfp/PasalCrossRef-Train-ID` was constructed by 3-family open-weight consensus (`Mistral-Small-3.2-24B-Instruct-2506`, `Gemma-4-26B-A4B-IT`, and `GPT-OSS-20B`) with **0% proprietary or adjudicator models in SFT or DPO training**. We explicitly note that `Mistral-Small-3.2-24B` was 1 of the 3 consensus teachers; our student **`Ministral-3-14B-Instruct-2512-BF16`** is a distinct dense `ministral3` architecture evaluated strictly on post-cutoff 2026 laws enacted after pretraining and disjoint from all training law families. Furthermore, on the `test_gold` slice where the 3 open-weight models disagreed and blinded adjudication wrote a custom gold label (`blinded_adj:custom`, `n = 61`), our fine-tuned model jumps **`+44.81 pp`** (`7.65% → 52.46%`), confirming genuine statutory reasoning rather than teacher mimicry.

---

## 2. Ministral-3-14B Architecture Engineering in White Circle Halo 1.3.1

Fine-tuning `mistralai/Ministral-3-14B-Instruct-2512-BF16` (`model_type: ministral3`, ~27 GB BF16, multimodal Pixtral vision backbone + 40-layer `H=5120, I=16384` dense text decoder) in **Halo 1.3.1** (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`) requires four critical architecture-specific engineering safeguards that we verified empirically:

1. **Strict `language_model`-only LoRA target regex (0 vision keys):** Using a bare projection list (`[q_proj, k_proj, ...]`) on `ministral3` silently adapts **168 Pixtral vision encoder modules** (`vision_tower.*` / `multi_modal_projector.*`). We enforce:
   ```yaml
   lora_target_modules: '.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'
   ```
   Post-training tensor audits confirm **exactly `560` BF16 LoRA tensors** (`40 layers × 7 projections × 2`), with **`0`** vision tower, projector, or tied `embed_tokens`/`lm_head` keys.
2. **Halo 1.3.1 `ministral3` compatibility:** `use_liger_kernel: false`, `text_only_model` omitted (Halo rejects `true` for `ministral3`), `assistant_message_template: "[/INST]"` for SFT completion-only masking, `use_reentrant: false` for gradient checkpointing, and `attn_implementation: sdpa` for Stage-2 DPO.
3. **Explicit system prompt in every single row:** Ministral-3's hub chat template injects today's calendar date whenever no system message is present. All `5,455` SFT rows, `690` DPO pairs, `487` 2026 eval prompts, and `100` controls carry an explicit system message (`0` missing).
4. **No double-BOS during inference:** Ministral-3's tokenizer has `add_bos_token: true` and `apply_chat_template(tokenize=False)` already emits a leading `<s>`. Passing `add_special_tokens=False` whenever `prompt.startswith(tok.bos_token)` avoids double-BOS degradation and is enforced identically in `eval_repro.py` and `reproduce.pyz`.

![End-to-end Halo 1.3.1 training, dev-set stage selection, and OpenRouter Frontier audit pipeline](assets/fig5_halo_pipeline.png)

---

## 3. Training, Stage-2 DPO + Exact `r=96` Stack Ablation, and Gate-1 Dev Selection

We ran the full two-stage Halo 1.3.1 pipeline on **Modal 1× H200** (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`, dedicated volume `pasal-mistral-vol`):

- **Stage-1 SFT (`recipe_sft.yaml`, `sb-gZySNntZROhEyjhdu5vmhZ`):** `train_v3_5k.jsonl` (`5,455` rows), `packing: true`, `max_length: 4096`, `r=64, alpha=128, dropout=0.0`, `lr=1.0e-4`, `2.0` epochs (`622/622` steps, `5,466s` = `91.1 min`, peak `47.1/143.8 GiB` VRAM). Training loss dropped `0.2674 → 0.0528` (`mean_token_accuracy 99.88%`). Artifact: `487,672,408` bytes (`488 MB` / `465 MiB` BF16, `55×` smaller than `27 GB` base, SHA-256 `d5b32de6a54b25e2729927fe43b555e98efe3a71a89e715894d7b5773724a028`).
- **Stage-1 Local NVMe Merge → Stage-2 Balanced DPO → Exact Mathematical `r=96` Stack (`recipe_dpo.yaml`, `stack_lora_adapters.py`, `sb-0TKW8s3z0b7CMmfKixMMEf`, `1,525.7s`, `$2.71`):** Merged Stage-1 onto local NVMe (`56.2s`), trained Stage-2 Balanced DPO on `dpo_pairs_v3.jsonl` (`690` pairs, `r=32, alpha=64`, `beta=0.1`, `lr=4.0e-6`, `1.0` epoch, `sdpa`, `87/87` steps in `1,405.0s`; loss `0.6931 → 0.2727`, reward margin `+1.436`, reward accuracy `95–100%`), and mathematically stacked Stage-1 (`r=64`) + Stage-2 (`r=32`) into ONE exact `r=96` (`alpha=192`, `731.47 MB`) PEFT adapter by concatenating `A = [A_1; A_2]` and `B = [(s_1/s_3) B_1, (s_2/s_3) B_2]`.
- **Exact GPU Stack Equivalence Verified:** Across all 560 tensors, **`delta_w_max_abs_diff_bf16 = 1.863e-09`** (`<< 1e-4` target!), and stock `Mistral3ForConditionalGeneration` + `PeftModel.from_pretrained` verified `gpu_top1_token_match_merged = true` and `gpu_top1_token_match_peft = true` (`results/train_summary.json`).

### Gate-1 Dev-Set Model Selection (`2025 dev_gold`, `n = 212`, 3 Seeds, `sb-x6K9EJKp1KfS4DBTe6fHne`)

Following strict zero-peeking discipline, we evaluated all three arms on `2025 dev_gold` **before** opening any 2026 test split:

| Dev Arm (`2025 dev_gold`, `n=212`, 3 seeds) | Adapter Size | Grounded EM | Semantic EM | Micro-F1 | Rep EM | Hard EM | Raw JSON | Broken Self-Links |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_zs` (`Ministral-3-14B` untouched) | — | 51.42% | 58.18% | 70.63% | 65.97% | 39.37% | 0.00% | 21 |
| **`stage1_sft` (`r=64`, released)** | **488 MB** | **89.94%** | 91.35% | **94.94%** | **96.88%** | **84.20%** | **100.00%** | **0** |
| `stage2_dpo_r96` (`r=64+32` stacked) | 731 MB | 89.78% | **91.67%** | 94.35% | **96.88%** | 83.91% | 99.84% | **0** |

**Key Scale-Dependent Scientific Finding:** Whereas our smaller `Qwen3-4B` model benefited significantly from Stage-2 Balanced DPO (`+1.60 pp`, `p = 0.0034`) to eliminate residual formatting/self-link mistakes, the larger `Ministral-3-14B` already achieved **89.94% dev EM, 94.94% F1, 100.0% raw JSON, and 0 broken self-links** after Stage-1 SFT alone. Stage-2 DPO (`r=96`) nudged Semantic EM by `+0.31 pp` (`91.35% → 91.67%`) but traded `-0.16 pp` on primary Grounded EM (`p = 0.606`, `2W/207T/3L`), `-0.60 pp` on Micro-F1 (`94.94% → 94.35%`), and `-0.16 pp` on Raw JSON while adding `243 MB` of adapter parameters. Obeying Gate 1, we selected and released **`stage1_sft` (`r=64`, `488 MB`)** as `ilhamfp/Pasal-CrossRef-Ministral-3-14B`.

---

## 4. Authentic OpenRouter Partner Track (`partner_tracks: [openrouter]`)

To test whether a compact local 14B fine-tune truly beats the 4 tested commercial/frontier APIs on OpenRouter—and to diagnose every single error our fine-tuned model still makes—we built a two-part reproducible **OpenRouter** pipeline (`openrouter_bench.py` + `openrouter_error_audit.py`) totaling **`2,485` verified HTTP 200 requests** and **`$8.1836` measured USD**, with every request logged with its OpenRouter `gen-...` receipt ID, upstream provider, token counts, USD cost, latency, and prompt/response SHA-256 (`results/openrouter_frontier_ledger.json`, `results/openrouter_receipt_samples.json`, `results/openrouter_residual_error_audit.json`).

### Part A: Cross-Family 4-Lab OpenRouter Baseline Suite (`2,435/2,435` HTTP 200)

| OpenRouter Model | Lab | Providers Routed | OK / Req | In Tok | Out Tok | Measured Cost | $/1k Articles | Median Lat | Test EM | Comb 487 EM | Comb F1 | Raw JSON | Broken Self |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mistralai/ministral-14b-2512` | Mistral | Mistral (487) | 487/487 | 1.40M | 212k | $0.1121 | $0.2302 | 4.25s | 52.99% | 56.26% | 73.91% | 0.0% | 27 |
| `deepseek/deepseek-v3.2` | DeepSeek | Baidu (356), DeepInfra (131) | 487/487 | 1.38M | 169k | $0.1931 | $0.3965 | 6.47s | 63.77% | 65.91% | 78.87% | 87.1% | 4 |
| `mistralai/mistral-large-2512` | Mistral (675B) | Bedrock (323), Mistral (164) | 487/487 | 1.40M | 248k | $0.9038 | $1.8558 | 2.92s | 65.27% | 66.32% | 78.56% | 0.0% | 35 |
| `openai/gpt-4.1` | OpenAI | OpenAI (482), Azure (5) | 487/487 | 1.30M | 192k | $3.4326 | $7.0485 | 2.39s | 70.36% | 72.07% | 85.75% | 100.0% | 2 |
| `anthropic/claude-haiku-4.5` | Anthropic | Bedrock (484), Google (2), Anthropic (1) | 487/487 | 1.71M | 257k | $2.9948 | $6.1496 | 2.58s | 72.75% | 74.33% | 84.88% | 0.0% | 18 |
| **Local `Pasal-CrossRef-Ministral-3-14B`** | **Ours (14B LoRA)** | **Local H200 BF16** | **1,461/1,461** | **4.23M (3s‡)** | **478k (3s‡)** | — | **$2.24* / $0.19†** | — | **88.92%** | **89.66%** | **95.19%** | **100.0%** | **0** |

<sub>‡Total token counters (`4,225,176` in / `477,591` out) span the full 3-seed matched evaluation job (`1,761` runs = `487` unseen 2026 legal + `100` controls × 3 seeds); legal accuracy columns (`1,461/1,461`) score strictly the `487` unseen 2026 legal articles × 3 seeds.</sub>

*Why the OpenRouter `mistralai/ministral-14b-2512` sanity check matters:* Hosted Ministral-14B scored **52.99%** on `test_gold` (`56.26%` combined), closely matching our local BF16 base at **54.59%** (`57.22%` combined). That proves our local base evaluation is completely non-strawman and properly formatted. Note also that OpenRouter's `mistralai/mistral-large-4-0` spent its 2,048-token budget on reasoning and rejected `reasoning.enabled=False` (HTTP 400), so we cleanly evaluated its non-reasoning flagship sibling `mistralai/mistral-large-2512` (`487/487` HTTP 200).

### Part B: Exhaustive OpenRouter Residual Failure Audit (`anthropic/claude-sonnet-4.6`, `50/50` Seed-42 Misses, `$0.5472`)

Across all `487` unseen 2026 articles (seed 42), `Pasal-CrossRef-Ministral-3-14B` achieved exact grounded match on `437/487` (`89.73%`) and missed **`50`** items. We routed all `50/50` misses through `anthropic/claude-sonnet-4.6` via OpenRouter (`50/50` HTTP 200, `$0.5472`, `34` minor / `15` moderate / `1` major):

| Audited Failure Category | Count (`n = 50`) | Share | Meaning for Pasal.id Production |
|---|---:|---:|---|
| `quote_boundary_only` | **15** | **30.0%** | Semantically exact target & relation; model trimmed a few chars of the verbatim quote so the strict deterministic substring gate rejected it (explains the `92.22%` SemEM vs `88.92%` GrndEM gap). |
| `model_issuer_or_field_error` | **13** | **26.0%** | Wrong or missing `issuer_region` / instrument field on local or delegated regulations. |
| `model_precision_extra` | **11** | **22.0%** | Over-extracted a generic or non-specific legal mention (e.g., *"peraturan perundang-undangan"*). |
| `model_recall_miss` | **8** | **16.0%** | Missed one link inside dense multi-citation lists or nested amending quotations. |
| `model_relation_or_scope_error` | **2** | **4.0%** | Right target statute, subtle boundary between `merujuk` vs `mengubah`/`mencabut` or `sebagian` vs `keseluruhan`. |
| `parse_error` *(auditor fallback)* | **1** | **2.0%** | Auditor (`claude-sonnet-4.6`) hit its `max_tokens=512` cap mid-analysis on a 9-ref `hard:pasal_perubahan_quoted_ref` recall miss (`reservev3-00054`) before closing its JSON label—**not** a model JSON failure (`Pasal-CrossRef-Ministral-3-14B` achieved `100.0%` valid raw JSON / `0` parse errors across all `1,461` runs). |

---

## 5. Final 2026 Post-Cutoff Results (`487` Articles / `416` Disjoint Families)

Both `base_zs` (`sb-S3I1kBuvS4X4koYbTDt62n`) and `tuned` (`sb-LNoYb9SUYUdz7Vy7mbo5W7`) ran inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1` on Modal 1× H200 with identical `prompts_sha256 = 0f86642f32ba0752a8b1328f3a0311e50ef22f6fb2254c6e91ea2fab3f736181`, `seeds = [42, 43, 44]`, `batch_size = 32`, `temperature = 0.2`, `top_p = 0.95`, `top_k = 64`, `add_special_tokens = False` (`1,761` total runs per arm).

### Paired 95% Law-Family Cluster Bootstrap CIs (`B = 5,000`)

| Split | Comparison (Tuned vs Baseline) | Tuned EM | Baseline EM | Delta (pp) | 95% Cluster CI | Item W / T / L | `p` (one-sided) |
|---|---|---:|---:|---:|---|---:|---:|
| `test_gold` (`n=334`, 301 fam) | vs Matched Local Base (`base_zs`) | 88.92% | 54.59% | **+34.33** | `[+29.41, +39.34]` | `133 / 198 / 3` | `0.0000` |
| `test_gold` (`n=334`, 301 fam) | vs Local Base (Semantic EM) | 92.22% | 63.67% | **+28.54** | `[+23.71, +33.33]` | `114 / 216 / 4` | `0.0000` |
| `test_gold` (`n=334`, 301 fam) | vs OpenRouter `ministral-14b-2512` | 88.92% | 52.99% | **+35.93** | `[+30.77, +40.96]` | `125 / 207 / 2` | `0.0000` |
| `test_gold` (`n=334`, 301 fam) | vs OpenRouter `deepseek-v3.2` | 88.92% | 63.77% | **+25.15** | `[+19.86, +30.37]` | `96 / 228 / 10` | `0.0000` |
| `test_gold` (`n=334`, 301 fam) | vs OpenRouter `mistral-large-2512` | 88.92% | 65.27% | **+23.65** | `[+18.96, +28.60]` | `87 / 242 / 5` | `0.0000` |
| `test_gold` (`n=334`, 301 fam) | vs OpenRouter `openai/gpt-4.1` | 88.92% | 70.36% | **+18.56** | `[+13.79, +23.62]` | `75 / 249 / 10` | `0.0000` |
| `test_gold` (`n=334`, 301 fam) | vs OpenRouter `claude-haiku-4.5` | 88.92% | 72.75% | **+16.17** | `[+11.75, +20.71]` | `65 / 261 / 8` | `0.0000` |
| `test_gold` (`n=334`, 301 fam) | vs Hand-tuned `upgraded_regex_v3` | 88.92% | 72.46% | **+16.47** | `[+11.84, +21.32]` | `67 / 258 / 9` | `0.0000` |
| `reserve_gold` (`n=105`, 99 fam) | vs Matched Local Base (`base_zs`) | 92.06% | 57.78% | **+34.29** | `[+24.92, +43.83]` | `40 / 64 / 1` | `0.0000` |
| `firecrawl_live` (`n=48`, 16 fam) | vs Matched Local Base (`base_zs`) | 89.58% | 74.31% | **+15.28** | `[+9.26, +21.43]` | `11 / 37 / 0` | `0.0000` |
| `combined_2026` (`n=487`, 416 fam) | vs Matched Local Base (`base_zs`) | 89.66% | 57.22% | **+32.44** | `[+28.47, +36.78]` | `184 / 299 / 4` | `0.0000` |

Per-seed stability of `Pasal-CrossRef-Ministral-3-14B` on `test_gold`: `89.22%` (s42), `88.62%` (s43), `88.92%` (s44) — `std = 0.24 pp`; on `firecrawl_live`: `89.58%` across all 3 seeds (`std = 0.00 pp`). On the Firecrawl live-verified subset of `test_gold` (`191` works / `204` items), accuracy jumps **`54.90% → 90.69%`**.

### Per-Stratum & Zero-Circularity Label-Source Breakdown (`test_gold`, 3 seeds)

| Stratum / Label Source (`test_gold`) | `n` (3s) | Local Base EM | Tuned EM | Gain |
|---|---:|---:|---:|---:|
| `representative` | 417 | 73.86% | **97.84%** | `+23.98 pp` |
| `hard:savings_clause` | 54 | 50.00% | **100.00%** | `+50.00 pp` |
| `hard:operative_repeal` | 72 | 34.72% | **95.83%** | `+61.11 pp` |
| `hard:generic_deleg` | 48 | 79.17% | **93.75%** | `+14.58 pp` |
| `hard:coord_list` | 81 | 18.52% | **88.89%** | `+70.37 pp` |
| `hard:tidak_berlaku_only` | 51 | 27.45% | **88.24%** | `+60.78 pp` |
| `hard:range` | 60 | 48.33% | **83.33%** | `+35.00 pp` |
| `hard:amend_chain` | 57 | 70.18% | **82.46%** | `+12.28 pp` |
| `hard:mengingat` | 57 | 50.88% | **73.68%** | `+22.81 pp` |
| `hard:pasal_perubahan` | 45 | 42.22% | **71.11%** | `+28.89 pp` |
| `hard:pasal_perubahan_quoted_ref` | 60 | 5.00% | **45.00%** | `+40.00 pp` |
| *Label source:* `triple_consensus` | 354 | 88.14% | **99.15%** | `+11.02 pp` |
| *Label source:* `blinded_adj:pick_cand` | 465 | 47.53% | **95.48%** | `+47.96 pp` |
| *Label source:* `blinded_adj:custom` | 183 | 7.65% | **52.46%** | `+44.81 pp` |

---

## 6. Honest Offline Pasal.id Replay (`226,798` Catalog Works, `test_gold`, Seed 42)

Using our deterministic catalog resolver (`pasal_replay.py`, `run_pasal_replay.py`), we replayed every model's seed-42 predictions directly against Pasal.id's 226,798-work public catalog snapshot (`results/pasal_replay_v3_test_2026.json`):

![Production impact on Pasal.id's 226,798-law catalog and OpenRouter cost-accuracy frontier](assets/fig4_production_impact.png)

| System (`test_gold`, `n = 334`, per 1k articles) | Valid Target/1k | Catalog-Resolved Valid/1k | Operative Links/1k | Unsafe Wrong/1k | Broken Self-Links/1k | Serving Cost / 1k |
|---|---:|---:|---:|---:|---:|---:|
| Pasal.id web regex (`crossref.ts`) | 1,050.9 | 748.5 | 0.0 | 847.3 | 164.7 | $0.00 |
| Hand-tuned `upgraded_regex_v3` | 2,332.3 | 946.1 | 200.6 | 227.5 | 0.0 | $0.00 |
| OpenRouter `ministral-14b-2512` | 2,218.6 | 1,003.0 | 227.5 | 359.3 | 12.0 | $0.24 |
| Local `Ministral-3-14B` Base | 2,266.5 | 1,003.0 | 230.5 | 293.4 | 9.0 | $2.90* |
| OpenRouter `deepseek-v3.2` | 2,194.6 | 1,006.0 | 254.5 | 239.5 | 3.0 | $0.40 |
| OpenRouter `mistral-large-2512` | 2,410.2 | 937.1 | 224.6 | 263.5 | 6.0 | $1.89 |
| OpenRouter `claude-haiku-4.5` | 2,395.2 | 910.2 | 254.5 | 119.8 | 9.0 | $6.12 |
| OpenRouter `openai/gpt-4.1` | 2,494.0 | 1,056.9 | 263.5 | 167.7 | 0.0 | $7.24 |
| **Pasal-CrossRef-Ministral-3-14B (ours)** | **2,739.5** | **1,068.9** | **263.5** | **83.8** | **0.0** | **$2.24* / $0.19†** |

- **Transparent unresolved external reasons (tuned):** `issuer_unconfirmed: 120` (correctly withheld because a regional decree cited another `Perda` without specifying its district), `not_found: 46` (newly enacted or unindexed decrees not yet in the snapshot), `ambiguous: 23` (multiple catalog rows match type+number+year). No silent fallback linking occurs.
- **Honest serving cost reporting:** Unoptimized eager BF16 `transformers` on Modal 1× H200 (`$6.3899/hr` all-in) runs at `0.79 art/s` (`$2.2383/1k`, down `22.7%` from base `$2.8953/1k` thanks to **`24.57%` fewer generated output tokens** because fine-tuning eliminates markdown fences and verbose prose). Because Modal and HF Jobs billing caps were reached across parallel workstreams before running a dedicated vLLM throughput job, we do **not** claim an unmeasured vLLM throughput number; instead we report both measured eager H200 cost (`$2.24/1k`) and the hosted 14B-tier rate equivalence (`$0.1852/1k`, computed directly by applying Mistral's measured `$0.0694/M` OpenRouter `ministral-14b-2512` blended token rate to our tuned model's measured token counts).

---

## 7. General Capability Controls & Candid Limitations

We evaluated `base_zs` and `tuned` on `100` unrelated general-capability controls (`× 3` seeds = `60` runs per category):

| Control Category (`n = 60` / category, 3 seeds) | Local Base | Tuned (`r=64`) | Delta |
|---|---:|---:|---:|
| `general/tools` (strict JSON tool call) | 0.00% | **100.00%** | `+100.00 pp` |
| `fresh/tools` (unseen tool schemas) | 0.00% | **100.00%** | `+100.00 pp` |
| `general/knowledge` | 88.33% | **85.00%** | `-3.33 pp` |
| `general/instructions` | 73.33% | **63.33%** | `-10.00 pp` |
| `general/math` (strict bare-number format) | 61.67% | 20.00% | `-41.67 pp` |
| `general/math` (extracted final answer) | 61.67% | **56.67%** | `-5.00 pp` |

**Candid limitations:**
1. **Formatting drift on math controls:** Strict bare-number math compliance dropped `61.67% → 20.00%` while extracted mathematical correctness held nearly flat (`61.67% → 56.67%`) because the tuned model prefixes brief reasoning steps before the final answer. Conversely, strict tool-call JSON compliance surged `0.0% → 100.0%` on both seen and fresh tool schemas (base wrapped JSON in markdown fences).
2. **Adapter disk footprint (`488 MB` BF16):** Because Ministral-3-14B has `H=5120`, `I=16384`, and `40` layers, `560` BF16 LoRA tensors at `r=64` occupy `488 MB` (`465 MiB`, `55×` smaller than the `27 GB` base weights) rather than `<250 MB`.
3. **Hardest legal edge case:** Nested quoted provisions inside amending articles (`hard:pasal_perubahan_quoted_ref`) rose `5.0% → 45.0%` (`+40.0 pp`)—a `9×` gain, yet still the hardest single stratum, motivating targeted synthetic amending-block augmentation in future work.
4. **Human legal audit pending:** Held-out 2026 labels (`n = 487`) combine 3-family open-weight consensus (`37.8%`) and blinded AI adjudication under deterministic substring gates (`62.2%`, comprising `45.6%` blinded pick + `16.6%` custom gold); independent Indonesian lawyer grading has not yet been performed.

---

## 8. Platforms used

- **OpenRouter (`partner_tracks: [openrouter]`):** Used natively via `openrouter_bench.py` and `openrouter_error_audit.py` for **`2,485` verified HTTP 200 API calls (`$8.1836` measured USD)**—`2,435` calls benchmarking 5 tested models across 4 labs (`anthropic/claude-haiku-4.5`, `openai/gpt-4.1`, `mistralai/mistral-large-2512` 675B, `deepseek/deepseek-v3.2` 685B, and hosted `mistralai/ministral-14b-2512`) over all 487 unseen 2026 articles, plus `50` calls routing every seed-42 residual miss through `anthropic/claude-sonnet-4.6` (`$0.5472`) for structured failure diagnosis. Every call is receipted with OpenRouter generation IDs, upstream providers, token counts, costs, latencies, and SHA-256 hashes (`results/openrouter_frontier_ledger.json`, `results/openrouter_receipt_samples.json`, `results/openrouter_residual_error_audit.json`).
- **Modal (Compute — transparently disclosed, NOT claimed in `partner_tracks`):** Used for 1× H200 training (`sb-gZySNntZROhEyjhdu5vmhZ`, `sb-0TKW8s3z0b7CMmfKixMMEf`), Gate-1 dev selection (`sb-x6K9EJKp1KfS4DBTe6fHne`), and matched 3-seed 2026 evaluation (`sb-S3I1kBuvS4X4koYbTDt62n`, `sb-LNoYb9SUYUdz7Vy7mbo5W7`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1` with volume `pasal-mistral-vol`.
- **Hugging Face Hub & Spaces:** Hosts frozen datasets (`ilhamfp/PasalCrossRef-Train-ID`, `ilhamfp/PasalCrossRef-Bench-2026`), released PEFT adapter (`ilhamfp/Pasal-CrossRef-Ministral-3-14B`), the Ministral static Space + SHA-256 pinned `reproduce.pyz` (`ilhamfp/PasalCrossRef-Ministral`), and our flagship multi-model explorer (`ilhamfp/PasalCrossRef`).
- **Licensing & Reproducibility:** `mistralai/Ministral-3-14B-Instruct-2512-BF16` is released under Apache-2.0; all PasalCrossRef code, adapter weights, and benchmark scripts are released under Apache-2.0; underlying Indonesian statutes are public-domain official government publications (UU No. 28/2014 Art. 43). One-command evaluation (`reproduce.pyz`) is pinned at Space commit `3373de8d595114eb66066236e4b80e7c1b8456f6` (SHA-256 `268abc55cb0f4127b6c7cd9772a24b7f0395bbcde41e6bd8d4133f84b5b0bc54`), automatically evaluating `mistralai/Ministral-3-14B-Instruct-2512-BF16` at `base_commit` (`b9da225f323f6deb8153d9db6b7fc401abca8b73`) and `ilhamfp/Pasal-CrossRef-Ministral-3-14B` at `HEAD`.
