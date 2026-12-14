# PasalCrossRef-Gemma: Grounded Indonesian Statutory Cross-References and Operative Links with Gemma-4-E4B on Modal

> *"We operate an Indonesian legal information platform. We took a real production data-processing problem, built a frozen zero-leakage evaluation from actual 2026 legislation, and used White Circle Halo 1.3.1 on Modal 1× H200 GPUs to turn `google/gemma-4-E4B-it` into a compact 399 MB stacked LoRA adapter that beats 6.5× larger Gemma-4-26B and serves at 19.3 articles/sec."*

**Track:** Gemma Post-Training (`ft-gemma`) + Best Use of Modal (`modal`)  
**Team lead: @ilhamfp** · **Branch:** `pasal-gemma-crossref` · **Platform:** [Pasal.id](https://pasal.id)  
**Base Model:** [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) (Gemma Terms of Use)  
**Released Stacked `r=96` LoRA Adapter (`399.3 MiB` BF16):** [`ilhamfp/Pasal-CrossRef-Gemma-4-E4B`](https://huggingface.co/ilhamfp/Pasal-CrossRef-Gemma-4-E4B)  
**Datasets:** [`ilhamfp/PasalCrossRef-Train-ID`](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID) (`<=2024`) · [`ilhamfp/PasalCrossRef-Bench-2026`](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026) (`487` post-cutoff 2026 items + `100` general controls)  
**Interactive Track Space:** [`https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Gemma`](https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Gemma) · **Flagship Explorer:** [`https://huggingface.co/spaces/ilhamfp/PasalCrossRef`](https://huggingface.co/spaces/ilhamfp/PasalCrossRef)  
**Live Modal-Backed Web Demo:** [`https://pasal.id/rujukan-ai`](https://pasal.id/rujukan-ai) ([EN](https://pasal.id/en/rujukan-ai)) · **X Post:** [`https://x.com/ilhamfputra/status/2132339178637811716`](https://x.com/ilhamfputra/status/2132339178637811716)  
**Halo Base Commit & Image:** `b9da225f323f6deb8153d9db6b7fc401abca8b73` · `public.ecr.aws/whitecircle/halo:hopper-1.3.1` & `halo:vllm-0.32.0-1.3.1`

---

## Plain-English Overview (Start Here)

We operate **[Pasal.id](https://pasal.id)**, a live production Indonesian legal platform serving **tens of thousands of daily visitors** browsing **226,798 public regulations**. Indonesian laws constantly reference, amend, and repeal one another. Our legacy pattern-matching rules (regex) missed more than half of valid citations, created **165 broken self-links per 1,000 articles**, and detected **zero** repeal or amendment links.

Running **White Circle Halo 1.3.1** end-to-end on **Modal 1× H200** GPUs (a single 67-minute run costing **$7.13** all-in), we post-trained **`google/gemma-4-E4B-it`** strictly on laws enacted up to 2024 and mathematically stacked Stage-1 SFT (`r=64`) + Stage-2 Balanced DPO (`r=32`) into **one exact `r=96` PEFT LoRA adapter (`399.3 MiB` BF16 — 40× smaller than 16 GB full weights, `max_delta_abs_diff = 9.31e-10`)**. Tested strictly on **487 unseen 2026 articles** across **416 disjoint law families**, full-article exact match jumped from **31.84% → 86.23%** on `test_gold` (**+54.39 pp**, beating 6.5× larger `Gemma-4-26B` by **+14.07 pp** and hand-tuned regex by **+13.77 pp**) and **87.50%** on live 2026 BPK PDFs—while preserving **zero forgetting** across general instruction, knowledge, and math controls and serving at **19.34 articles/sec (`$0.0717/1k` GPU-only)** on Modal 1× H200 vLLM.

![What a legal cross-reference looks like across Pasal.id's 226,798 laws](assets/fig1_problem_pdf_web.png)

![Before vs After: Why pattern-matching regex breaks and how Gemma-4-E4B fixes it](assets/fig2_regex_vs_model.png)

---

## 1. The Real Production Problem on Pasal.id

[Pasal.id](https://pasal.id) indexes **226,798** public Indonesian regulations spanning national statutes (`UU`, `Perppu`, `PP`, `Perpres`), ministerial/agency rules (`Permen`, `Kepmen`, `Perban`, `POJK`, `PBI`, `PKPU`), and regional ordinances (`Perda`, `Pergub`, `Perbup`, `Perwali`, `Qanun`, `Perdasus`). Two real engineering problems block trustworthy citation graphs in production:

1. **Legacy regex breaks on legal context and misses operative relations.** Pasal.id's batch extractor (`extract_citations.py`) hits only `458.1` target-valid links/1k (`0.0` operative/1k). The web linker (`crossref.ts`) emits **`164.7` false self-links/1k** when clauses cite external constitutions (*"Pasal 17 ayat (3) UUD 1945"*) or quote provisions inside amending `Pasal I` blocks, and extracts **zero** `mengubah` / `mencabut` / `menyatakan_tidak_berlaku` operative edges.
2. **Off-the-shelf models fail strict JSON/grounding rules or cost too much.** Untouched `google/gemma-4-E4B-it` wraps every answer in markdown fences (`0.0%` raw JSON valid) and reaches only **31.84%** Grounded EM on 2026 legislation. Even 6–8× larger zero-shot models (`Qwen3-32B` `52.69%`, `Mistral-Small-3.2-24B` `67.37%`, `Gemma-4-26B-A4B` `72.16%`) still fall 14–34 points short of production reliability.

For every legislative unit (`mengingat`, `batang_tubuh`, `ketentuan_penutup`, or intact amending `pasal_perubahan`), the model must emit strict raw JSON `{"references": [...]}` specifying `relation`, `scope`, `target_kind`, `instrument_type`, `number`, `year`, `issuer_region`, provision coordinates (`pasal`, `ayat`, `huruf`, `angka`), and a **verbatim contiguous `evidence` substring** verified deterministically via `check_evidence()` ([schema.py](schema.py), [scorer.py](scorer.py)).

---

## 2. Frozen Zero-Leakage, Zero-Circularity Benchmark

We train and evaluate on the exact frozen, SHA-256-verified **PasalCrossRef V3** benchmark (zero modifications to datasets or scorer; `test_scorer.py` passes `12/12`):
- **Training (`<= 2024` laws, 0% Gemini 4 Neon):** `ilhamfp/PasalCrossRef-Train-ID`
  - `train_v3_5k.jsonl` (`5,455` rows, SHA-256 `665f32bb82921b2de5e4b03379211c793299a773dfd253674ab2dd38a6c4f407`)
  - `dpo_pairs_v3.jsonl` (`690` zero-skew 1:1 balanced pairs: `140` recall / `410` equal-count / `140` precision, SHA-256 `5a1216baa1e1dc62765928500d9ef2bf645296ea12350f1c006b6b2427628aa4`)
  - Built 100% from 3 open-weight consensus teachers (`Mistral-Small-3.2-24B`, `Gemma-4-26B-A4B`, `gpt-oss-20b`) + deterministic `check_evidence()` and statutory rules.
- **Evaluation (`100% post-cutoff 2026` + 2025 dev):** `ilhamfp/PasalCrossRef-Bench-2026`
  - `dev_gold.jsonl` (`2025`, `n=212`, `196` families, SHA-256 `3d476fdd...`) — **ALL recipe/stage selection done strictly here before opening 2026 splits**
  - `test_gold.jsonl` (`2026`, `n=334`, `301` families, SHA-256 `9f4f0b3f...`)
  - `reserve_gold.jsonl` (`2026`, `n=105`, `99` families, SHA-256 `ff087c56...`)
  - `firecrawl_live_2026_gold.jsonl` (`2026` live BPK PDFs across 8 tiers, `n=48`, `16` disjoint laws, SHA-256 `97c41bc8...`)
  - `control_prompts.jsonl` / `control_answers.jsonl` (`n=100` unrelated general prompts, 0% overlap with preservation rows)

---

## 3. Gemma-4-E4B Halo 1.3.1 Method, Exact `r=96` LoRA Stacking & Dev Selection

![How we post-trained Gemma-4-E4B on Modal with Halo 1.3.1](assets/fig5_halo_pipeline.png)

### 3.1 Mandatory Gemma-4-E4B Halo 1.3.1 Configuration
`google/gemma-4-E4B-it` (`model_type: gemma4`, 42 text layers, 262k vocab, `global_head_dim=512`, plus vision and audio towers) requires five pre-verified Halo 1.3.1 guardrails that we validated in a 5-step smoke test (`sb-g0NJH2x9iUtFxxVWtmW8pP` + `sb-hDcn8sJ8mB650nmWgQgC56`) before full training:
1. **Stock E4B chat template preserved:** Left `chat_template` unset (`force_chat_template: false`) — never applying 26B/31B's `gemma4-chat.jinja`, which injects an artificial closed thought channel E4B does not emit. Set `assistant_message_template: "<|turn>model\n"` and `pad_token: "<pad>"`.
2. **Attention backend & Halo `#411` per-tower audio fix:** Set `attn_implementation: sdpa` (required because `global_head_dim=512` is rejected by FA2/FA3/FA4; Halo 1.3.1 `#411` leaves the audio tower on `eager` and runs `sdpa_flex_sliding` on text layers). For standalone evaluation (`eval_repro.py`) and GPU verification (`stack_lora_adapters.py`), we pass Transformers 5.26's exact per-sub-config dict `{"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}`, set `add_special_tokens=False` (preventing double `<bos>` since E4B's stock template emits `<bos>`), and stop on Gemma-4's complete stop set `eos_token_id=[1, 106, 50]` (`<eos>`, `<turn|>`, `<|tool_response>`).
3. **Packing & language-model-only LoRA regex:** Enabled `packing: true` for SFT (never `padding_free: true` or `text_only_model: true`). Targeted strictly the **258** text projections via:
   `lora_target_modules: '.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'`
   excluding vision/audio `Gemma4ClippableLinear` wrappers and tied `embed_tokens`/`lm_head`.
4. **Stage-2 Balanced DPO (standard Halo PEFT DPO):** Confirmed during smoke testing that Halo 1.3.1's `use_chunked_dpo_logprobs: true` explicitly refuses both PEFT and multimodal composite models (`halo/trainers/preference/chunked_dpo.py`), so we run standard Halo 1.3.1 PEFT DPO (`use_peft: true`, implicit reference via adapter disable, `gradient_checkpointing: true`, `per_device_train_batch_size: 1`, `gradient_accumulation_steps: 8`, `beta: 0.1`, `loss_type: sigmoid`, `lr: 4e-6`, `num_train_epochs: 1.0`) — matching official `examples/preference/gemma4/dpo-gemma4-26b-a4b-tulu3-prefmix-ep.yaml` and fitting comfortably in ~45 GiB on 1× H200 (141 GB).
5. **Mathematically Exact Stacked `r=96` LoRA Export ([stack_lora_adapters.py](stack_lora_adapters.py)):** Inside a **single unbroken 66.9-minute Modal 1× H200 job (`sb-6jzrRddlYvHf95BbOYSu0X`, `$7.13` all-in)**:
   - Stage-1 SFT LoRA (`r=64, alpha=128`, 2 epochs, `lr=1e-4`, `train_loss=0.01222`, final token acc `99.87%`): `53.8 min` (`266.2 MiB` BF16).
   - Local NVMe merge via `scripts/after_training/merge_peft_adapters.py --dtype bfloat16`: `57.1s`.
   - Stage-2 Balanced DPO LoRA (`r=32, alpha=64`, 1 epoch, `lr=4e-6`, `beta=0.1`, loss `0.6931 → 0.4928`, zero entropy collapse): `10.8 min` (`133.1 MiB` BF16).
   - Exact algebraic stacking on all `258` matching projections ($A = [A_1; A_2]$, $B = [B_1, B_2]$, $r = 64 + 32 = 96$, $\alpha = 192$, $s = 2.0$): produces **one portable `399.26 MiB` (`418.7 MB`) BF16 PEFT adapter** (40× smaller than 16.0 GB full BF16 weights). Verified on GPU (`stack_verification.json`): **`max_delta_abs_diff_saved = 9.31e-10`** (`< 1e-4`), `max_weight_abs_diff_vs_seq_merge = 0.00195` (single BF16 ULP from sequential double rounding), `top1_match_stacked_vs_seq = true`, `reload_verified = true`.

### 3.2 Gate 1: 2025 Dev Selection (`dev_gold`, `n = 212`, 3 seeds)
Before opening any 2026 split, we evaluated all 3 arms inside one matched Modal 1× H200 job (`sb-fDjJQflimDTjG4jz32Re4N`, [results/dev_gemma_candidates.json](results/dev_gemma_candidates.json)):

| Dev Arm (`dev_gold`, `n=212`, 3 seeds) | RawJSON | Grnd EM | Sem EM | Micro-F1 | Rep EM | Hard EM | FSelf | `gen/tools` | `fresh/tools` | `gen/instr` | `gen/know` | `gen/math` (strict/ext) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_zs` (`google/gemma-4-E4B-it`) | 0.0% | 32.08% | 33.02% | 48.14% | 45.14% | 21.26% | 0 | 100.0% | 100.0% | 86.7% | 86.7% | 70.0% / 70.0% |
| `sft_stage1` (Halo 1.3.1 SFT `r=64`) | 100.0% | 86.95% | 89.31% | **92.42%** | 94.79% | 80.46% | 27 | 100.0% | 95.0% | **90.0%** | **91.7%** | **70.0% / 70.0%** |
| **`sft_dpo_stacked` (Stacked `r=96`, SELECTED)** | **100.0%** | **87.74%** (**+0.79**) | **89.47%** | 90.90% | **95.14%** | **81.61%** (**+1.15**) | **24** | **100.0%** | **95.0%** | **90.0%** | **91.7%** | **70.0% / 70.0%** |

Strictly on 2025 `dev_gold`, Stage-2 Balanced DPO improved headline Grounded EM (**+0.79 pp**), Hard EM (**+1.15 pp**), Representative EM (**+0.35 pp**), and reduced false self-links (`27 → 24`) with zero regression across all 5 general control suites (the slight F1 dip traced to a single 9-ref `pasal_perubahan_quoted_ref` item, `devv3-00101`). We locked `sft_dpo_stacked` (`ilhamfp/Pasal-CrossRef-Gemma-4-E4B`) before touching any 2026 split.

---

## 4. Final 2026 Post-Cutoff Results (`n = 487` / `416` Disjoint Law Families)

![Accuracy jump on unseen 2026 Indonesian regulations](assets/fig3_improvement_chart.png)

Base `google/gemma-4-E4B-it` and our uploaded Hub adapter `ilhamfp/Pasal-CrossRef-Gemma-4-E4B` were evaluated inside **one single matched Modal 1× H200 job** (`sb-PZd2t7BJ8kP9gFo4w55zi2`, 3 seeds `42/43/44`, BF16, `batch_size=32`, `temperature=0.2, top_p=0.95, top_k=64, max_new_tokens=2048`), alongside Stage-1 SFT ablation (`sb-GQXVBScBOA6Noej0pt3If0`) and Modal H200 vLLM LoRA/Merged serving benchmarks (`sb-A1ZjF8GTyYhzzk8FvNO5jd` & `sb-Hb2qmIox8wIm2ERoH000F8`; full JSON in [results/final_gemma_report.json](results/final_gemma_report.json)):

| System | Test EM (`n=334`) | Test SemEM | Test TgtEM | Test F1 | Test Hard | Reserve EM (`n=105`) | FC Live PDF (`n=48`) | Combined 487 EM | False Self (487) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pasal.id prod `extract_citations.py` | 16.17% | 16.17% | 17.07% | 0.88% | 8.21% | 13.33% | 37.50% | 17.66% | 0 |
| Pasal.id prod `crossref.ts` | 21.86% | 21.86% | 23.95% | 13.17% | 12.31% | 20.00% | 41.67% | 23.41% | 91 |
| Untouched `Gemma-4-E4B-it` (matched, 3s) | 31.84% | 35.03% | 35.93% | 53.43% | 23.93% | 34.92% | 54.17% | 34.70% | 17 (3s) |
| `GPT-OSS-20B` (zero-shot) | 45.81% | 47.90% | 52.99% | 37.63% | 29.74% | 48.57% | 58.33% | 47.64% | 2 |
| `Qwen3-32B` (8× larger, zero-shot) | 52.69% | 59.28% | 61.98% | 68.63% | 41.03% | 56.19% | 60.42% | 54.21% | 49 |
| `Mistral-Small-3.2-24B` (6× larger, zs) | 67.37% | 74.25% | 76.35% | 78.73% | 56.92% | 71.43% | 77.08% | 69.20% | 61 |
| `Gemma-4-26B-A4B` (6.5× larger same family, zs) | 72.16% | 77.84% | 79.94% | 80.89% | 60.51% | 80.00% | 81.25% | 74.74% | 17 |
| Fixed `upgraded_regex_v3` | 72.46% | 72.46% | 74.85% | 84.96% | 60.00% | 74.29% | 79.17% | 73.51% | 0 |
| Halo 1.3.1 Stage-1 SFT (`r=64`, 3s) | 84.83% | 87.53% | 87.82% | 89.57% | 76.58% | 85.40% | 86.81% | 85.15% | 78 (3s) |
| `Pasal-CrossRef-Qwen3-4B` (`ft-hf` sibling, 3s) | 85.23% | 88.52% | 89.82% | 92.06% | 76.92% | 92.38% | 85.42% | 86.79% | 0 |
| **Pasal-CrossRef-Gemma-4-E4B (Stacked `r=96`, 3s)** | **86.23%** | **88.52%** | **89.02%** | **90.30%** | **78.46%** | **84.76%** | **87.50%** | **86.04%** | **84 (3s)** |
| Modal vLLM Dynamic LoRA (`r=96`, greedy, 1s) | 85.93% | 88.32% | 88.62% | 89.94% | 77.95% | 85.71% | 87.50% | 86.04% | 23 (1s) |
| Modal vLLM Merged NVMe Fold (greedy, 1s) | 85.93% | 88.32% | 88.92% | 89.75% | 77.95% | 85.71% | 87.50% | 86.04% | 24 (1s) |

### Paired 95% Law-Family Cluster Bootstrap CIs (`B = 5,000`)
- **`test_gold` (`301` families):**
  - vs matched base `Gemma-4-E4B`: **+54.39 pp** `[+49.04, +59.64]` (`192W/141T/1L`, `p < 1e-5`)
  - vs Stage-1 SFT (`r=64`): **+1.40 pp** `[+0.10, +2.95]` (`9W/321T/4L`, `p = 0.0208`)
  - vs 6.5× larger same-family `Gemma-4-26B-A4B`: **+14.07 pp** `[+10.19, +18.15]` (`52W/278T/4L`, `p < 1e-5`)
  - vs 8× larger `Qwen3-32B`: **+33.53 pp** `[+28.10, +38.82]` (`121W/207T/6L`)
  - vs 6× larger `Mistral-24B`: **+18.86 pp** `[+14.20, +23.43]` (`72W/255T/7L`)
  - vs `GPT-OSS-20B`: **+40.42 pp** `[+35.21, +45.71]` (`140W/192T/2L`)
  - vs fixed `upgraded_regex_v3`: **+13.77 pp** `[+9.62, +18.21]` (`56W/270T/8L`)
  - vs sibling `Pasal-CrossRef-Qwen3-4B`: **+1.00 pp** `[-1.88, +4.00]` (`20W/300T/14L`)
- **`reserve_gold` (`99` families):** vs base **+49.84 pp** `[+40.25, +59.29]` (`54W/50T/1L`, `p < 1e-5`).
- **`firecrawl_live_2026` (`16` strictly disjoint live-PDF families):** vs base **+33.33 pp** `[+23.08, +43.75]` (`17W/31T/0L`, `p < 1e-5`); vs 6.5× larger `Gemma-4-26B` **+6.25 pp** `[+1.26, +13.49]` (`p = 0.0090`).
- **Combined 2026 (`416` families):** **+51.33 pp** `[+46.98, +55.72]` vs base (`263W/222T/2L`); **+11.29 pp** `[+8.10, +14.57]` vs `Gemma-4-26B`; **+12.53 pp** `[+9.13, +16.05]` vs `upgraded_regex_v3`.

### Zero-Circularity Label-Source & Per-Stratum Breakdown (`test_gold`, 3 seeds)
- `triple_consensus` (`118 × 3 = 354` runs): **100.00% GrndEM / 100.00% F1**!
- `blinded_adj:pick_cand` (`155 × 3 = 465` runs): **93.55% GrndEM / 95.48% SemEM / 97.34% F1**!
- `blinded_adj:custom` (`61 × 3 = 183` runs — hard non-consensus items where all three 20B–26B teachers score `0.0–4.9%` EM [`GPT-OSS` `0.0%`, `Gemma-26B` `3.3%`, `Mistral-24B` `4.9%`] and untouched `Gemma-4-E4B` scores `6.56%`): **40.98% GrndEM / 48.63% SemEM / 75.01% F1** (`+34.4 pp` over base, `+36.1–41.0 pp` over teachers) despite 0% adjudicator labels in training!
- **Per-stratum highlights (`test_gold`, matched base → tuned):** `representative` (139): `42.9% →` **97.1%** · `hard:generic_deleg` (16): `4.2% →` **100.0%** · `hard:savings_clause` (18): `27.8% →` **100.0%** · `hard:operative_repeal` (24): `25.0% →` **95.8%** (+15.3 pp above Qwen3-4B!) · `hard:pasal_perubahan` (15): `51.1% →` **86.7%** (+8.9 pp above Qwen3-4B!) · `hard:coord_list` (27): `21.0% →` **86.4%** · `hard:tidak_berlaku_only` (17): `13.7% →` **84.3%** (+15.7 pp above Qwen3-4B!) · `hard:amend_chain` (19): `19.3% →` **73.7%** · `hard:range` (20): `30.0% →` **68.3%** · `hard:mengingat` (19): `50.9% →` **63.2%** · `hard:pasal_perubahan_quoted_ref` (20): `0.0% →` **28.3%**.

---

## 5. Honest Offline Pasal.id Replay (`226,798` Catalog Works) & Modal vLLM Serving

![Production impact on Pasal.id's 226,798-law catalog](assets/fig4_production_impact.png)

Replayed through Pasal.id's unchanged `WorkIndex.resolve()` over **226,798 works** on `test_gold` (`n=334`, seed 42; [results/pasal_replay_gemma_test_2026.json](results/pasal_replay_gemma_test_2026.json)):

| System | Tgt-Valid / 1k | Catalog Tgt / 1k | Full-Valid / 1k | Operative / 1k | Catalog Exact / 1k | Unsafe / 1k | False Self / 1k | GPU $/1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pasal.id prod `extract_citations.py` (legacy) | 458.1 | 455.1 | 15.0 | 0.0 | 15.0 | 65.9 | 0.0 | $0.0000 |
| Pasal.id prod `crossref.ts` (legacy) | 1,050.9 | 748.5 | 314.4 | 0.0 | 26.9 | 847.3 | 164.7 | $0.0000 |
| Fixed `upgraded_regex_v3` | 2,332.3 | 946.1 | 2,308.4 | 200.6 | 931.1 | 227.5 | 0.0 | $0.0000 |
| Untouched `Gemma-4-E4B-it` | 1,440.1 | 712.6 | 1,395.2 | 74.8 | 673.6 | 386.2 | 0.0 | $2.4396 |
| Halo 1.3.1 Stage-1 SFT (`r=64`) | 2,571.9 | 997.0 | 2,556.9 | 260.5 | 991.0 | 149.7 | 18.0 | $1.5746 |
| **Pasal-CrossRef-Gemma-4-E4B (Stacked `r=96`)** | **2,595.8** | **1,000.0** | **2,577.8** | **257.5** | **994.0** | **131.7** | **15.0** | **$0.0717** |
| Pasal-CrossRef-Gemma-4-E4B (+ fast zero-ref router) | 2,595.8 | 1,000.0 | 2,577.8 | 257.5 | 994.0 | 131.7 | 15.0 | $0.0663 |
| Modal vLLM Dynamic LoRA (`r=96`, c=32) | 2,583.8 | 1,003.0 | 2,568.9 | 257.5 | 997.0 | 140.7 | 15.0 | $0.1950 |
| Modal vLLM Merged NVMe Fold (c=64) | 2,586.8 | 1,003.0 | 2,568.9 | 257.5 | 997.0 | 149.7 | 15.0 | $0.0717 |

- **Transparent unresolved catalog breakdown (`test_gold`, 334 articles):** `issuer_unconfirmed: 110`, `not_found: 47` (valid 2026 or niche regulations not yet indexed in Pasal.id's catalog — reported transparently and never penalized as false negatives), `ambiguous: 18`, `unknown_type: 4`.
- **Modal 1× H200 vLLM serving trade-off (`halo:vllm-0.32.0-1.3.1`):**
  - Dynamic LoRA (`--enable-lora --max-lora-rank 128`, c=32): `7.11 articles/sec` (`2,150 output tok/s`, `$0.1950/1k` GPU-only / `$0.2497/1k` all-in Modal).
  - Pure-safetensors 10-second NVMe shard fold (`vllm_2026_merged`, c=64): **`19.34 articles/sec`** (`5,866.4 output tok/s`, **2.72× faster**, all 487 unseen 2026 articles in **`25.18s`**, **`$0.0717/1k` GPU-only / `$0.0918/1k` all-in Modal**) with **0.00 pp accuracy drift** across all three 2026 splits!

---

## 6. General Capability Controls & Candid Limitations

- **100 Unrelated General Controls (0% prompt overlap, 3 seeds, 300 graded runs):** Overall across all 5 buckets rises **`88.67% → 89.33%` (`+0.67 pp`)** — `general/tools` **100.0%** (base 100.0%), `general/instructions` **90.0%** (base 86.7%, **+3.3 pp**), `general/knowledge` **91.7%** (base 86.7%, **+5.0 pp**), `general/math` **70.0% strict / 70.0% extracted** (base `70.0% / 70.0%`, **0.0 pp zero forgetting** — far superior retention vs `Qwen3-4B`!), and `fresh/tools` **95.0%** (base 100.0%, `-5.0 pp`, 3/60 misses).
- **Remaining errors (`test_gold` seed 42: `45/334` misses):** `28` missed/extra target (concentrated in `hard:pasal_perubahan_quoted_ref` and long `mengingat`/`range` lists), `8` verbatim evidence-quote shortenings (`88.52%` SemEM vs `86.23%` GrndEM), `6` false self-link items (`15.0/1k` — all inside nested quoted `Pasal I` blocks, down `-90.9%` vs prod web's `164.7/1k`), `2` relation-only, `1` invalid JSON.
- **Adapter size note:** Stacking `r=64` SFT + `r=32` DPO across all 258 `language_model` attention+MLP projections of Gemma-4-E4B (42 layers, `intermediate_size=10240`) yields `209.3M` LoRA parameters = **`399.26 MiB` (`418.7 MB`)** in BF16 — 40× smaller than the 16.0 GB full BF16 weights and well within HF's 100 GB storage budget.
- **Evaluation limitation:** Independent Indonesian lawyer IAA has not yet been completed on held-out gold labels (a stratified 40-item blind human audit sheet is prepared for owner review). Always keep deterministic `check_evidence()` gating enabled in production and route flagged `pasal_perubahan_quoted_ref` clauses to human review.

---

## 7. Platforms Used & Exact Reproducibility

- **Modal (`partner_tracks: [modal]`) — 100% of GPU compute + live serverless web deployment:**
  - `10` total `1× NVIDIA H200 (141 GB SXM)` Sandboxes with Modal Volume v2 (`pasal-gemma-crossref-vol`, zero custom Docker builds via official Halo ECR containers): `7` completed, `3` early smoke/diagnostic, **`270.93` total GPU minutes (`$22.53` GPU-only / `$28.85` all-in @ `$0.001386/s` H200 + CPU + RAM)**; `256.64` completed GPU minutes (`$27.33` all-in). Full itemized receipt ledger with every Modal Sandbox ID (`sb-...`) in [results/modal_cost_ledger.json](results/modal_cost_ledger.json).
  - Powered 5-step smoke validation (`sb-hDcn8sJ8mB650nmWgQgC56`), single-job 66.9-min Halo 1.3.1 SFT+Merge+DPO+Stack training (`sb-6jzrRddlYvHf95BbOYSu0X`, **`$7.13`** all-in), 2025 dev 3-arm selection (`sb-fDjJQflimDTjG4jz32Re4N`), official matched 3-seed 2026 evaluation (`sb-PZd2t7BJ8kP9gFo4w55zi2`), Stage-1 SFT 2026 ablation (`sb-GQXVBScBOA6Noej0pt3If0`), and both Modal vLLM serving benchmarks (`sb-A1ZjF8GTyYhzzk8FvNO5jd` LoRA & `sb-Hb2qmIox8wIm2ERoH000F8` NVMe-folded merged, **`19.34 articles/sec`**, **`$0.0717/1k` GPU-only / `$0.0918/1k` all-in**).
  - **Live serverless production deployment:** Modal serverless **L40S** vLLM inference powers our live Pasal.id web application at [pasal.id/rujukan-ai](https://pasal.id/rujukan-ai) ([EN](https://pasal.id/en/rujukan-ai)), connecting Halo training on Modal H200 Sandboxes directly to live user-facing Indonesian legal citation extraction.
  - Self-contained Modal runner included at [modal_runner.py](modal_runner.py).
- **White Circle Halo 1.3.1 (`hopper-1.3.1` & `vllm-0.32.0-1.3.1`):** Official training scripts, `#411` Gemma-4 audio-tower fix, and vLLM serving container.
- **Hugging Face Hub:** Hosts frozen shared datasets (`PasalCrossRef-Train-ID`, `PasalCrossRef-Bench-2026`), base model (`google/gemma-4-E4B-it`), compact stacked `r=96` LoRA adapter (`ilhamfp/Pasal-CrossRef-Gemma-4-E4B`), and static interactive Space (`ilhamfp/PasalCrossRef-Gemma`).
- **Upstream benchmark provenance (disclosed; NOT claimed in `partner_tracks`):** Frozen shared V3 datasets were originally assembled upstream using Firecrawl v2 and 3 open-weight teachers on HF Jobs; this submission claims strictly `partner_tracks: [modal]`.

All scripts (`train.sh`, `evaluate.sh`, `recipe_sft.yaml`, `recipe_dpo.yaml`, `stack_lora_adapters.py`, `modal_runner.py`, `eval_repro.py`, `data_pipeline/`, `controls/`) live cleanly under `competition/pasal_crossref/` and verify dataset SHA-256 digests automatically before running.
