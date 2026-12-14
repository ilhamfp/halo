# PasalCrossRef-Muse: Post-Training Meta Muse-Glimmer-30B with White Circle Halo 1.3.1 for Indonesia's 228,681 Laws

- **Team lead:** `@ilhamfp`
- **Track:** Meta Post-Training (`ft-meta`) · **Branch:** `pasal-meta-crossref` (`base_commit: b9da225f323f6deb8153d9db6b7fc401abca8b73`) · **Partner tracks claimed:** None (`partner_tracks: []`)
- **Base model:** `meta-models/Muse-Glimmer-30B` (pinned revision `1297fd7dfeac4598948a5d15886968435c81c2b7`, Apache-2.0, 52-layer multimodal `MuseGlimmerForConditionalGeneration`)
- **Released adapter (`548.54 MB` exact stacked `r=48` BF16 PEFT, Apache-2.0):** `ilhamfp/Pasal-CrossRef-Muse-Glimmer-30B`
- **Live Interactive Demos & Explorers:** [Muse Space](https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Muse) · [Flagship 6-Model Explorer](https://huggingface.co/spaces/ilhamfp/PasalCrossRef) · [Pasal.id Rujukan AI Demo](https://pasal.id/rujukan-ai)
- **Published Launch Post:** https://x.com/ilhamfputra/status/2132339178637811716
- **Frozen SHA-256-Verified Datasets:** `ilhamfp/PasalCrossRef-Train-ID` (strictly `<=2024`, 0% Meta teachers) · `ilhamfp/PasalCrossRef-Bench-2026` (100% post-cutoff 2026)

---

## 1. Motivation & Production Problem on Pasal.id

We operate **[Pasal.id](https://pasal.id)**, a live Indonesian legal platform serving **tens of thousands of daily visitors** across **228,681 public regulations** across national legislation (`UU`, `PP`, `Perpres`, `Permen`, `POJK`, `PBI`) and regional ordinances (`Perda`, `Pergub`, `Perbup`, `Perwali`). Indonesian statutory clauses continuously cite definitions (`merujuk`), declare statutory authority (`dasar_hukum`), partially amend older articles (`mengubah`), or repeal prior regulations (`mencabut` / `menyatakan_tidak_berlaku`).

Pasal.id's legacy regex linkers break systematically on real legislative prose:
- `extract_citations.py` (legacy batch extractor): **16.17%** full-article exact match and **0.88%** grounded micro-F1 on unseen 2026 statutes.
- `crossref.ts` (deployed web auto-linker): **21.86%** exact match, **13.17%** grounded F1, **164.7 broken self-links per 1,000 articles** whenever an amending clause quotes an external article (e.g., linking quoted `"Pasal 5 ayat (1)"` back to the amending law itself), and **0.0** operative amend/repeal links.

We post-trained **`meta-models/Muse-Glimmer-30B`** inside White Circle's official **`public.ecr.aws/whitecircle/halo:hopper-1.3.1`** container on a single H200 GPU to produce strict, schema-validated, verbatim-evidence-grounded JSON cross-references—turning a strong but slow, truncation-prone 30B reasoning model into a compact, zero-self-link, `2.0×` faster specialist.

---

## 2. Method & Muse-Glimmer-30B Halo 1.3.1 Engineering

### 2.1 Zero-Leakage, Zero-Circularity V3 Data Split
All training and evaluation splits use the frozen, SHA-256-verified PasalCrossRef V3 corpus:
- **Training (`ilhamfp/PasalCrossRef-Train-ID`, strictly `<=2024` laws, 0% Meta models):**
  - `train_v3_5k.jsonl` (`sha256: 665f32bb82921b2de5e4b03379211c793299a773dfd253674ab2dd38a6c4f407`): **5,455** SFT examples synthesized via 3-family open-weight consensus (`Mistral-Small-3.2-24B`, `Gemma-4-26B-A4B`, `GPT-OSS-20B`) with deterministic quote verification—**0% Meta models** and **0% proprietary frontier models**.
  - `dpo_pairs_v3.jsonl` (`sha256: 5a1216baa1e1dc62765928500d9ef2bf645296ea12350f1c006b6b2427628aa4`): **690** 1:1 ref-count-balanced preference pairs (140 recall / 410 equal-count nuance / 140 precision) explicitly targeting verbatim quote preservation, external amendment scoping, and zero false self-links.
- **Model & recipe selection (`dev_gold.jsonl`, 2025, `n=212`, `sha256: 3d476fdd...`):** Exclusively used for Gate 1 selection and reasoning-effort probing.
- **Held-out 2026 evaluation (`ilhamfp/PasalCrossRef-Bench-2026`, 100% post-cutoff 2026, 0 law-family overlap with train/dev):**
  - `test_gold.jsonl` (`n=334`, 301 law families, `sha256: 9f4f0b3f...`)
  - `reserve_gold.jsonl` (`n=105`, 99 law families, `sha256: ff087c56...`)
  - `firecrawl_live_2026_gold.jsonl` (`n=48`, 16 disjoint official BPK PDFs across 8 regulatory tiers, `sha256: 97c41bc8...`)
  - `control_prompts.jsonl` / `control_answers.jsonl` (`n=100` unrelated tool, instruction, knowledge, and math controls)

### 2.2 Reasoning-Effort Probe & Native Channel Parsing (`muse-glimmer-reasoning-effort.jinja`)
Before training, we ran a controlled probe (`results/muse_effort_probe.json`, Modal `sb-VepSOlmFpgpU0OSPPcdkGD`) on `dev_gold[:12]` across Halo's `jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja` settings (`none`, `low`, `high`) using native `to=user<|message|>` extraction (matching vLLM `--reasoning-parser muse_glimmer`):

| `reasoning_effort` (`dev_gold[:12]`) | Runtime (s) | Output Tokens | Reasoned Prompts | Length Truncations | Valid JSON |
|---|---:|---:|---:|---:|---:|
| `none` | 113.84 | 6,580 | 12 / 12 | 0 | 12 / 12 |
| **`low` (selected)** | **69.81** | **6,101** | **12 / 12** | **0** | **12 / 12** |
| `high` | 145.25 | 12,134 | 12 / 12 | 2 | 10 / 12 |

Crucial finding: untouched `Muse-Glimmer-30B` emits `to=self<|message|>` reasoning blocks even under `reasoning_effort="none"`, and `reasoning_effort="low"` is both fastest (`69.81s` vs `113.84s` / `145.25s`) and avoids `high`-effort truncations. We therefore pinned `reasoning_effort="low"` uniformly across every arm (`base_zs`, `sft_stage1`, `tuned`) for a strictly matched comparison.

### 2.3 Exact Stacked `r=48` PEFT Recipe on Halo 1.3.1 (1× H200)
`MuseGlimmerForConditionalGeneration` is a 52-layer multimodal composite (`~60 GB` BF16). Three Halo 1.3.1 constraints shaped our clean single-GPU pipeline (`train.sh`, `recipe_sft.yaml`, `recipe_dpo.yaml`):
1. **Language-only regex targeting (`364` LM projections / `728` LoRA A/B tensors, `0` vision/projector parameters):** `.*language_model\.layers\.\d+\.(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))` keeps vision weights frozen and avoids `use_liger_kernel` / `use_chunked_dpo_logprobs` incompatibilities on multimodal composites.
2. **Local NVMe streaming merge between SFT and DPO:** Because Halo's `dpo.py` rejects raw adapter directories (`reject_adapter_directory`), we ran `scripts/after_training/merge_peft_adapters.py --streaming` locally on NVMe (`162.5s`) before launching Stage-2 PEFT DPO (`ref_model=None`, zero duplicate GPU copy).
3. **Algebraically exact `r=32 + r=16 → r=48` stacking (`548.54 MB`, `max_delta = 0.0`):** Because both LoRA stages target the exact same 364 linear projections (728 LoRA A/B tensors) with identical scaling (`alpha/r = 2.0`), concatenating `A = cat([A_sft, A_dpo], dim=0)` and `B = cat([B_sft, B_dpo], dim=1)` in BF16 produces a single stock-PEFT `r=48, alpha=96` adapter (`575,188,288` bytes = **548.54 MB**, **109× smaller** than a 60 GB full merge) verified on GPU (`max_delta_abs_diff = 0.0`, `max_weight_abs_diff = 2.44e-4` BF16 rounding, `top1_token_match = true`, `logits_finite = true`).

**Single unbroken training run (`sb-KwMZZ0LIxheRjPdA6li4fP`, `141.5 min`, `$15.07` all-in):**
- **Stage-1 SFT (`recipe_sft.yaml`):** 1.0 epoch, 95 steps (`bs=2, ga=16, packing=true, max_length=4096, cosine lr=6e-5, r=32, alpha=64`), `5,150.7s`, final `loss=0.003144`, `mean_token_accuracy=0.9988`, `794,006` unmasked output tokens.
- **Streaming NVMe merge:** `162.5s`.
- **Stage-2 Balanced DPO (`recipe_dpo.yaml`):** 1.0 epoch, 44 steps (`bs=1, ga=16, max_length=4096, cosine lr=4e-6, beta=0.1, sigmoid, r=16, alpha=32`), `2,017.5s`, final `loss=0.5102`, `rewards/accuracies=1.0`, `rewards/margins=+0.4071`, `mean_token_accuracy=0.9979`.

---

## 3. Results

### 3.1 Gate 1: 2025 `dev_gold` Selection (`n=212`, seed 42)

| Arm (`dev_gold`, `n=212`) | RawJSON | GrndEM | SemEM | GrndF1 | RepEM | HardEM | FSelf |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_muse_low` (untouched Muse-30B) | 94.3% | 86.32% | 88.68% | 84.47% | 90.62% | 82.76% | 0 |
| `sft_r32_ep1` (Stage-1 SFT only) | 100.0% | 88.68% | 90.57% | 92.29% | 95.83% | 82.76% | 0 |
| **`sft_dpo_r48` (Stacked SFT+DPO, winner)** | **100.0%** | **89.15%** | **91.98%** | **92.95%** | **95.83%** | **83.62%** | **0** |

### 3.2 Matched 3-Seed Unseen 2026 Evaluation (`487` Articles / `416` Disjoint Families)
All three Muse-Glimmer-30B arms (`tuned`, `sft_stage1`, `base_zs`) ran sequentially inside **one single matched Modal 1× H200 sandbox** (`sb-QzO6QZm56o30QYRgbKL0qT`, `public.ecr.aws/whitecircle/halo:hopper-1.3.1`, BF16, `batch_size=40`, seeds `42/43/44`, `temp=0.2, top_p=0.95, top_k=64, max_new_tokens=2048`, `reasoning_effort=low`) with **100% `prompt_sha256` parity** across all `1,761` prompt-seed pairs per arm (`5,283` total generations).

| System | `test_gold` (`n=334`) | Test SemEM | Test TgtEM | Test F1 | RepEM | HardEM | `reserve` (`n=105`) | `firecrawl_live` (`n=48`) | Combined `487` | FSelf (487) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `prod_extract_citations` | 16.17% | 16.17% | 17.07% | 0.88% | 27.34% | 8.21% | 13.33% | 37.50% | 17.66% | 0 |
| `prod_web_crossref` | 21.86% | 21.86% | 23.95% | 13.17% | 35.25% | 12.31% | 20.00% | 41.67% | 23.41% | 91 |
| `upgraded_regex_v3` | 72.46% | 72.46% | 74.85% | 84.96% | 89.93% | 60.00% | 74.29% | 79.17% | 73.51% | 0 |
| `Pasal-CrossRef-Qwen3-4B` (V3 ref, 3s) | 85.23% | 88.52% | 89.82% | 92.06% | 96.88% | 76.92% | 92.38% | 85.42% | 86.79% | 0 |
| `sft_stage1` (Halo SFT `r=32`, 3s) | 85.63% | 90.82% | 92.42% | 92.12% | 95.68% | 78.46% | 87.62% | 89.58% | 86.45% | 0 |
| `base_zs` (Untouched Muse-30B, 3s) | 86.93% | 89.62% | 89.82% | 86.03% | 93.77% | 82.05% | 85.40% | 90.28% | 86.93% | 0 |
| **`tuned` (Ours, Stacked `r=48`, 3s)** | **89.32%** | **91.62%** | **92.91%** | **94.54%** | **97.12%** | **83.76%** | **89.52%** | **88.19%** *(93.75% Sem)* | **89.25%** | **0** |

- **Per-seed stability of `tuned` on `test_gold`:** `88.92%` (seed 42), `89.52%` (seed 43), `89.52%` (seed 44) — `std = 0.35 pp`.
- **Firecrawl live-verified subset of `test_gold` (`204` items × 3 seeds = `612` evals):** `base_zs` **87.25%** → `sft_stage1` **85.62%** → **`tuned` 90.03%** (`+2.78 pp`).
- **Truncation & token compression (`587 × 3 = 1,761` prompts/arm):**
  - `base_zs`: `3,795.07s`, `1,217,523` output tokens (`691.4` mean tok/prompt across all 1,761 runs), **`1,761/1,761` reasoned**, **`90` length truncations** (`63` test, `23` reserve, `4` live PDF), `93.7%` test RawJSON.
  - `sft_stage1`: `1,833.68s`, `398,773` output tokens (`226.4` mean tok/prompt), `0` reasoned, **`0` truncations**, `100.0%` test RawJSON.
  - **`tuned`**: **`1,907.55s` (`1.99×` faster)**, **`395,548` output tokens (`224.6` mean tok/prompt, `3.08×` fewer)**, `0` reasoned, **`0` truncations**, **`100.0%` test & reserve RawJSON** (`99.3%` live PDF).

### 3.3 Paired 95% Law-Family Cluster Bootstrap CIs (`B=5,000`, seed `2026`)

| Comparison | Split | Metric | Delta (pp) | 95% CI (pp) | One-sided `p` | Item W / T / L |
|---|---|---|---:|---|---:|---|
| `tuned` vs `base_zs` | `test_gold` (301 fam.) | `grounded_exact` | +2.40 | `[-0.41, +5.10]` | `0.04900` | `37W / 279T / 18L` |
| `tuned` vs `base_zs` | `test_gold` (301 fam.) | `target_exact` | **+3.09** | **`[+0.30, +5.82]`** | **`0.01340`** | `34W / 288T / 12L` |
| `tuned` vs `sft_stage1` | `test_gold` (301 fam.) | `grounded_exact` | **+3.69** | **`[+1.62, +5.99]`** | **`0.00040`** | `18W / 314T / 2L` |
| `tuned` vs `Qwen3-4B` (tuned) | `test_gold` (301 fam.) | `grounded_exact` | **+4.09** | **`[+1.09, +7.25]`** | **`0.00480`** | `27W / 297T / 10L` |
| `tuned` vs `upgraded_regex_v3` | `test_gold` (301 fam.) | `grounded_exact` | **+16.87** | **`[+12.61, +21.41]`** | **`0.00000`** | `62W / 267T / 5L` |
| `tuned` vs `prod_web_crossref` | `test_gold` (301 fam.) | `grounded_exact` | **+67.47** | **`[+62.49, +72.29]`** | **`0.00000`** | `228W / 106T / 0L` |
| `tuned` vs `base_zs` | `combined_2026` (416 fam.) | `grounded_exact` | +2.33 | `[-0.27, +4.73]` | `0.03600` | `54W / 402T / 31L` |
| `tuned` vs `base_zs` | `combined_2026` (416 fam.) | `semantic_exact` | **+2.53** | **`[+0.07, +4.92]`** | **`0.02200`** | `49W / 412T / 26L` |
| `tuned` vs `base_zs` | `combined_2026` (416 fam.) | `target_exact` | **+3.35** | **`[+0.91, +5.78]`** | **`0.00380`** | `51W / 415T / 21L` |
| `tuned` vs `sft_stage1` | `combined_2026` (416 fam.) | `grounded_exact` | **+2.81** | **`[+1.05, +4.62]`** | **`0.00020`** | `23W / 458T / 6L` |
| `tuned` vs `Qwen3-4B` (tuned) | `combined_2026` (416 fam.) | `grounded_exact` | **+2.46** | **`[+0.07, +4.82]`** | **`0.02040`** | `31W / 437T / 19L` |

### 3.4 Per-Stratum & Zero-Circularity Label-Source Breakdown (`test_gold`, 3 seeds)

| Stratum (`test_gold`, pooled 3 seeds) | `n` (3s) | Regex V3 | `base_zs` | `sft_stage1` | **`tuned` (GrndEM / SemEM)** |
|---|---:|---:|---:|---:|---:|
| `representative` | 417 | 89.9% | 93.8% | 95.7% | **97.1%** / 97.1% |
| `hard:generic_deleg` | 48 | 93.8% | 97.9% | 100.0% | **100.0%** / 100.0% |
| `hard:savings_clause` | 54 | 88.9% | 98.1% | 100.0% | **100.0%** / 100.0% |
| `hard:operative_repeal` | 72 | 62.5% | 94.4% | 93.1% | **95.8%** / 95.8% |
| `hard:coord_list` | 81 | 70.4% | 88.9% | 77.8% | **92.6%** / 96.3% |
| `hard:pasal_perubahan` | 45 | 53.3% | 86.7% | 91.1% | **88.9%** / 88.9% |
| `hard:range` | 60 | 55.0% | 91.7% | 71.7% | **86.7%** / 86.7% |
| `hard:tidak_berlaku_only` | 51 | 58.8% | 88.2% | 72.5% | **82.4%** / 88.2% |
| `hard:mengingat` | 57 | 57.9% | 73.7% | 73.7% | **73.7%** / 84.2% |
| `hard:amend_chain` | 57 | 57.9% | 61.4% | 68.4% | **68.4%** / 84.2% |
| `hard:pasal_perubahan_quoted_ref` *(hardest edge case)* | 60 | 5.0% | 40.0% | 41.7% | **48.3%** / 51.7% |

By gold label provenance on `test_gold` (3 seeds):
- `triple_consensus` (`n=354`): `base_zs` **98.9%** → **`tuned` 100.0% EM / 100.0% F1**.
- `blinded_adj:pick_cand` (`n=465`): `base_zs` **90.1%** → **`tuned` 95.9% EM / 98.9% F1**.
- `blinded_adj:custom` (`n=183`, where all 3 open teachers scored 0% EM): `base_zs` **55.7%** → `tuned` **51.9% EM / 85.2% F1** (honest non-circular stress test: high F1 but verbatim/multi-clause misses remain).

### 3.5 100 General Controls (3 Seeds = 300 Evals/Arm) — Honest Reasoning-Compression Tradeoff

| Control Suite | Untouched `base_zs` (`to=self` CoT) | Stage-1 SFT (`0` CoT) | **`tuned` (`0` CoT)** | Delta vs Base |
|---|---:|---:|---:|---:|
| `fresh/tools` (20×3) | 100.00% | 100.00% | **100.00%** | +0.00 pp |
| `general/tools` (20×3) | 96.67% | 100.00% | **100.00%** | **+3.33 pp** |
| `general/knowledge` (20×3) | 100.00% | 100.00% | **100.00%** | +0.00 pp |
| `general/instructions` (20×3) | 96.67% | 90.00% | **88.33%** | -8.33 pp |
| `general/math` strict / extracted (20×3) | 96.67% / 100.00% | 71.67% / 83.33% | **75.00% / 83.33%** | -21.67 / -16.67 pp |
| **Overall Pooled Strict (300 evals)** | **98.00%** | **92.33%** | **92.67%** | **-5.33 pp** |

Why this occurs: `base_zs` emitted multi-hundred-token `to=self` reasoning traces on `100%` of prompts (including math and complex constraint prompts), whereas direct-JSON post-training taught the `r=48` adapter to emit answers immediately with `0` reasoning tokens. Stage-2 Balanced DPO recovered `+3.33 pp` strict math over SFT (`71.67% → 75.00%`), while preserving `100.0%` tool use and factual knowledge. Because our release is a portable `548.54 MB` LoRA adapter, Pasal.id attaches it strictly for statutory batch extraction and detaches it for general reasoning workloads.

### 3.6 Honest Pasal.id Production Replay (`228,681` Live-Exported Works, `test_gold` seed 42)
Replayed offline against Pasal.id's unchanged `WorkIndex.resolve()` loaded with our read-only snapshot of **228,681** public regulations (`1× H200` @ `$4.50/hr` GPU-only):

| System | TgtVal/1k | CatTgt/1k | FullVal/1k | Op/1k | CatEx/1k | Unsafe/1k | FSelf/1k | Est. $/1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prod_extract_citations` | 458.1 | 455.1 | 15.0 | 0.0 | 15.0 | 65.9 | 0.0 | $0.0000 |
| `prod_web_crossref` | 1,050.9 | 751.5 | 314.4 | 0.0 | 26.9 | 847.3 | 164.7 | $0.0000 |
| `upgraded_regex_v3` | 2,332.3 | 949.1 | 2,308.4 | 200.6 | 931.1 | 227.5 | 0.0 | $0.0000 |
| `base_muse_30b` (untouched) | 2,230.5 | 709.6 | 2,230.5 | 248.5 | 709.6 | 21.0 | 0.0 | $3.2470 |
| `sft_muse_30b` (Stage-1 SFT) | 2,655.7 | 1,059.9 | 2,619.8 | 260.5 | 1,035.9 | 80.8 | 0.0 | $1.5689 |
| **`tuned_muse_30b` (Ours)** | **2,742.5** | **1,056.9** | **2,715.6** | **266.5** | **1,038.9** | **68.9** | **0.0** | **$1.6321** |
| **`tuned_muse_30b_hybrid`** *(7.5% trivial-zero bypass)* | **2,742.5** | **1,056.9** | **2,715.6** | **266.5** | **1,038.9** | **68.9** | **0.0** | **$1.5099** |

Error diagnosis on `test_gold` seed 42 (`37/334` misses vs `41/334` for `base_zs`):
- `base_zs`: `20` invalid JSON (length truncations!), `10` missed/extra target, `9` evidence quote only, `2` issuer only.
- **`tuned`**: **`0` invalid JSON**, `24` missed/extra target (concentrated in dense multi-clause amendments), `8` evidence quote only (caught by deterministic `check_evidence()`), `5` relation only (`0` false self-links).

---

## 4. Compute Ledger & Full Reproducibility

100% of `ft-meta` GPU compute ran on Modal `1× NVIDIA H200` (141 GiB SXM) Sandboxes inside official Halo `public.ecr.aws/whitecircle/halo:hopper-1.3.1` containers (disclosed transparently; Modal is **not** claimed in `partner_tracks` for `ft-meta`):
- `sb-VepSOlmFpgpU0OSPPcdkGD` (`smoke_v1` effort probe + base dev): `29.0 min`, `$3.08`
- `sb-o9tbKqMF6IEyOHYKTGMoSW` (`smoke_v2` 5-step SFT+merge+DPO+stack parity): `10.7 min`, `$1.14`
- `sb-KwMZZ0LIxheRjPdA6li4fP` (winning single unbroken SFT+DPO+stack run): `141.5 min`, `$15.07`
- `sb-72lPOdBwkgbALvOjU7X1Wk` (aborted secondary LR candidate at spend cap): `53.1 min`, `$5.65`
- `sb-QzO6QZm56o30QYRgbKL0qT` (single-job matched 3-seed 2026 eval, all 3 arms): `127.2 min`, `$13.55`
- **Total:** `5` jobs, `361.45` GPU min (`~$38.49` all-in; itemized in `results/meta_compute_ledger.json`).

Every dataset file, training script (`train.sh`), evaluation script (`evaluate.sh`, `eval_repro.py`), and standalone `reproduce.pyz` (`sha256: 23aace87146d07177cba74d24dad5a825a779e10e3631403ef882236cec44c2c`) verifies SHA-256 checksums before execution.

---

## 5. Candid Limitations

1. **Statistical precision vs. a strong 30B zero-shot reasoning baseline:** Because untouched `Muse-Glimmer-30B` already reaches `86.93%` `test_gold` EM (when given 2,048 tokens for `to=self` CoT), the 95% law-family cluster CI for `GrndEM` slightly crosses zero (`+2.40 pp [-0.41, +5.10]`, one-sided `p=0.0490` on test; `+2.33 pp [-0.27, +4.73]`, `p=0.0360` on combined 487). However, `TgtEM` (`+3.35 pp [+0.91, +5.78]`, `p=0.0038`), `SemEM` (`+2.53 pp [+0.07, +4.92]`, `p=0.0220`), `GrndF1` (`+8.51 pp`), Stage-2 DPO over SFT (`+3.69 pp [+1.62, +5.99]`, `p=0.0004`), truncation elimination (`90 → 0`), and `2.0×` speedup are all strong and consistent.
2. **Firecrawl live PDF quote trims (`n=48`):** `SemEM` and `TgtEM` improve `+3.47 pp` (`90.28% → 93.75%`), while strict `GrndEM` dips `-2.08 pp` (`90.28% → 88.19%`) from 2 UUD 1945 quote-gate trims and 1 malformed JSON (`99.3%` RawJSON). Deterministic quote checks remain mandatory before auto-publishing.
3. **General-control reasoning-compression tradeoff:** Suppressing `to=self` traces cuts generation tokens `3.08×` and latency `2.0×`, but reduces non-CoT math (`96.67%/100.0% → 75.0%/83.33%`) and strict instruction adherence (`96.67% → 88.33%`). Keep the `549 MB` adapter detached for general-purpose prompts.
4. **Human legal review & serving engine:** Held-out gold labels combine 3-family open-weight consensus with deterministic-gate blinded adjudication; independent Indonesian legal-counsel inter-annotator agreement remains future work. Throughput (`0.77–0.83` articles/sec, `$1.63/$1.51` per 1k) reflects HF Transformers BF16 `bs=40`; dedicated vLLM continuous batching was not separately benchmarked for `Muse-Glimmer-30B`.
