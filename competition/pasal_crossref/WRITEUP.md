# PasalCrossRef-Nemotron: Post-Training NVIDIA Nemotron-3.5-Lightning-30B-A3B with Halo 1.3.1, Nebius Token Factory, and Tavily for Indonesia's 228,681 Laws

- **Team lead:** `@ilhamfp`
- **Track:** Nemotron Post-Training (`ft-nemotron`) + Best Use of Nebius (`nebius`: Nebius Token Factory + Tavily)
- **Branch:** `pasal-nemotron-crossref`
- **Base model:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`model_type: nemotron_h`, 31.6B total / 3B active, 23 Mamba-2 + 23 MoE + 6 Attention layers)
- **Released adapter (Apache-2.0, 53.2 MB exact stacked PEFT):** https://huggingface.co/ilhamfp/Pasal-CrossRef-Nemotron-3.5-Lightning
- **Interactive Track Space & 487-Article 2026 Explorer:** https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Nemotron
- **Flagship Cross-Track Explorer:** https://huggingface.co/spaces/ilhamfp/PasalCrossRef
- **Live Production Demo on Pasal.id:** https://pasal.id/rujukan-ai
- **X Post:** https://x.com/ilhamfputra/status/2132339178637811716
- **Training & Benchmark Datasets:** `ilhamfp/PasalCrossRef-Train-ID` (strictly `<=2024`, 0% Nemotron teachers) · `ilhamfp/PasalCrossRef-Bench-2026` (100% post-cutoff 2026)

---

## 1. What We Built and Why

We operate **[Pasal.id](https://pasal.id)**, a live production Indonesian legal platform serving **tens of thousands of daily visitors** browsing **228,681 public regulations** across national statutes (`UU`, `PP`, `Perpres`, `Permen`, `POJK`, `PBI`) and regional ordinances (`Perda`, `Pergub`, `Perbup`, `Perwali`). Every Indonesian legislative unit cross-references other provisions—citing definitions (`merujuk`), stating statutory authority (`dasar_hukum`), partially amending articles (`mengubah`), or repealing older regulations (`mencabut` / `menyatakan_tidak_berlaku`).

Pasal.id's deployed regex extractors fail systematically on real legislative prose:
- `extract_citations.py` (legacy batch extractor) achieves **16.17%** exact match and **0.88%** grounded micro-F1 on unseen 2026 statutes.
- `crossref.ts` (current web auto-linker) achieves **21.86%** exact match, emits **164.7 broken self-links per 1,000 articles** whenever an amending clause quotes an external article (e.g., mistaking a quoted `"Pasal 5 ayat (1)"` inside an amendment of PMK 118/2023 for a link to the current regulation), and captures **0.0** operative amendment/repeal relationships.

We post-trained **`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`** using **White Circle Halo 1.3.1** (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`) on a single H200 GPU (`expert_parallel_size: 1`, `use_grouped_gemm: true`) to produce strict, schema-validated, verbatim-evidence-grounded JSON cross-references, and paired it with a production **Nebius Token Factory + Tavily** verification and last-mile `.go.id` resolution layer.

---

## 2. Method & Nemotron-3.5-Lightning Halo 1.3.1 Engineering

### 2.1 Zero-Leakage, Zero-Circularity V3 Data Split
All training and validation data come from the frozen, SHA-256-verified PasalCrossRef V3 corpus:
- **Training (`ilhamfp/PasalCrossRef-Train-ID`, strictly `<=2024` laws):**
  - `train_v3_5k.jsonl` (`sha256: 665f32bb82921b2de5e4b03379211c793299a773dfd253674ab2dd38a6c4f407`): 5,455 SFT examples synthesized via 3-family open-weight consensus (`Mistral-Small-3.2-24B`, `Gemma-4-26B-A4B`, `GPT-OSS-20B`) — **0% Nemotron models** and **0% proprietary frontier models** in training.
  - `dpo_pairs_v3.jsonl` (`sha256: 5a1216baa1e1dc62765928500d9ef2bf645296ea12350f1c006b6b2427628aa4`): 690 ref-count-balanced preference pairs (140 recall / 410 equal / 140 precision) enforcing verbatim quote grounding, amending-article external targeting, and zero false self-links.
- **Model & recipe selection (`dev_gold.jsonl`, 2025, `n=212`, `sha256: 3d476fdd...`):** Used exclusively for Gate 1 selection and pre-registering the Nebius escalation trigger.
- **Held-out 2026 evaluation (`ilhamfp/PasalCrossRef-Bench-2026`, 100% post-cutoff 2026, 0 family overlap with train/dev):**
  - `test_gold.jsonl` (`n=334`, 301 law families, `sha256: 9f4f0b3f...`)
  - `reserve_gold.jsonl` (`n=105`, 99 law families, `sha256: ff087c56...`)
  - `firecrawl_live_2026_gold.jsonl` (`n=48`, 16 disjoint official BPK PDFs across 8 regulatory tiers, `sha256: 97c41bc8...`)
  - `control_prompts.jsonl` / `control_answers.jsonl` (`n=100` unrelated tool, instruction, knowledge, and math controls)

### 2.2 Portable Zero-Storage Stacked PEFT on Hybrid Mamba-2 + MoE
Nemotron-3.5-Lightning's `nemotron_h` architecture presents two non-trivial PEFT constraints in Halo 1.3.1:
1. Stock `peft` refuses `out_proj` on Mamba-2 blocks (`peft#4254`), and Halo's `merge_peft_adapters.py` refuses Nemotron-H MoE expert LoRA (`up_proj`/`down_proj`), forcing full-expert LoRA runs to export a ~59 GB merged BF16 checkpoint.
2. Halo 1.3.1's `use_chunked_dpo_logprobs: true` explicitly guards for full fine-tuning only (`halo/trainers/preference/chunked_dpo.py`); PEFT DPO must use `use_chunked_dpo_logprobs: false` (TRL's native adapter-disabled reference forward pass with zero duplicate model copy).

We verified via a 10-step smoke test (`6b1ec4df83f78225c4a2ca3e`) and full single-job training run (`6b1ec6f9cc12545d6566d221`, **81.3 minutes** on 1× H200) that targeting **`[q_proj, k_proj, v_proj, o_proj, in_proj]`** (zero `conv1d`, zero `out_proj`) clears the `>=80%` `dev_gold` threshold while staying 100% portable:
- **Mandatory Halo 1.3.1 config:** `expert_parallel_size: 1`, `use_grouped_gemm: true`, `trust_remote_code: false`, `pad_token: "<unk>"`, `assistant_message_template: "<|im_start|>assistant\n"`, `moe_balancing: bias_update`, `packing: true` (SFT), `gradient_checkpointing_kwargs: {use_reentrant: true}`, `max_length: 4096`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Stage-1 SFT (`recipe_sft.yaml`):** 2 epochs, 620 steps (`bs=1, ga=16`, cosine `lr=1e-4`, `r=32, alpha=64`), `4,042.3s`, final `loss=0.04661`, `mean_token_accuracy=0.9907` (`26.6 MB` adapter).
- **Streaming NVMe merge:** `34.8s` via `scripts/after_training/merge_peft_adapters.py --streaming`.
- **Stage-2 Balanced DPO (`recipe_dpo.yaml`):** 1 epoch, 87 steps (`bs=1, ga=8`, cosine `lr=4e-6`, `beta=0.1`, `r=32, alpha=64`, `use_chunked_dpo_logprobs: false`), `751.5s`, final `loss=0.6447`, `rewards/accuracies=0.725`, `rewards/margins=+0.1065`.
- **Exact mathematical stacking:** Since both stages target the identical 5 module names with identical scaling (`alpha/r = 2.0`), concatenating `A = cat([A_sft, A_dpo], dim=0)` and `B = cat([B_sft, B_dpo], dim=1)` yields an algebraically exact single **`r=64, alpha=128` (`53.2 MB`, 94 tensors)** standard PEFT adapter (`sha256=5ba35b7b471c4e578664ecbfbb967975cee5a04db2aead1e19e3e4a740f43eae`) that reloads natively in stock `PeftModel.from_pretrained` in **12.65s** (**1,180× smaller** than the 63 GB BF16 base).

### 2.3 Two Key Empirical Engineering Discoveries
1. **Preserving Pretrained MoE Router Biases (`+3.78 pp` on `dev_gold`):** Under `moe_balancing: bias_update`, Halo exports 23 `e_score_correction_bias` tensors (`router_balancing_biases.pt`). On Gate 1 `dev_gold` (`n=212`, HF Job `6b1eda7683f78225c4a2dec7`), loading those updated router biases degraded accuracy from **82.55% → 78.77%** because the routed expert weights themselves were frozen under portable LoRA—shifting routing away from pretrained Indonesian/JSON expert specialization. Keeping the base model's native pretrained router biases (`use_router_bias=False`) simultaneously boosted `dev_gold` EM by **+3.78 pp** and guaranteed 100% zero-sidecar stock `PeftModel` compatibility.
2. **Chat Template & 3.0× Decode Speedup (`torch._grouped_mm`):**
   - Passing `enable_thinking=False` to `apply_chat_template` appends `<|im_start|>assistant\n<think></think>`, matching Halo SFT tokenization 100% and avoiding wasted CoT budgets on both base and fine-tuned models.
   - Stock `transformers` `NemotronHExperts.forward` loops in Python over 128 experts × 23 layers per decode step. An in-place weight transpose (`experts.up_proj` / `down_proj`) plus pure PyTorch `torch._grouped_mm` dispatch (zero extra VRAM, zero Halo runtime imports) achieved a **2.98× speedup** in HF Job `6b1ee8bc83f78225c4a2eae2` (`bs=48` 128-tok decode: **19.49s → 6.55s**), powering both our matched 3-seed evaluation and `reproduce.pyz`.

---

## 3. Results

### 3.1 Gate 1: 2025 `dev_gold` Model & Recipe Selection (`n=212`)

| Arm (`eval_dev_nemotron_v1`, seed 42) | RawJSON | GrndEM | SemEM | TgtEM | GrndF1 | RepEM | HardEM | FSelf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_zs` (Untouched Nemotron-3.5-Lightning) | 99.1% | 32.08% | 33.49% | 37.26% | 41.86% | 51.04% | 16.38% | 28 |
| Nebius `Nemotron-3.5-Super-VL` (120B, 4× larger) | 97.6% | 66.51% | 69.34% | 72.17% | 74.51% | 75.00% | 59.48% | 3 |
| `sft_ep1` (Stage-1 SFT ep1 + bias) | 100.0% | 71.23% | 74.53% | 76.89% | 82.97% | 87.50% | 57.76% | 0 |
| `sft_ep2` (Stage-1 SFT ep2 + bias) | 100.0% | 78.30% | 81.60% | 84.43% | 86.04% | 89.58% | 68.97% | 0 |
| `sft_dpo_bias` (Stacked SFT+DPO + router bias) | 99.5% | 78.77% | 82.08% | 84.43% | 88.31% | 91.67% | 68.10% | 0 |
| **`sft_dpo_pure_peft` (Pure stock `PeftModel`, native router)** | **100.0%** | **82.55%** | **83.96%** | **87.74%** | **89.41%** | **94.79%** | **72.41%** | **3** |

### 3.2 Matched 3-Seed Unseen 2026 Evaluation (`487` Articles / `416` Disjoint Families)
All three local Nemotron arms (`base_zs`, `sft_stage1`, `tuned`) were evaluated sequentially in **one matched single-job 1× H200 container** (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`, BF16, `batch_size=48`, seeds `42/43/44`, `temperature=0.2`, `top_p=0.95`, `top_k=64`, `enable_thinking=False`, `use_router_bias=False`, `grouped_mm_layers=23`, `6,099.9s`).

| System | `test_gold` (`n=334`) | Test SemEM | Test TgtEM | Test F1 | RepEM | HardEM | `reserve` (`n=105`) | `firecrawl_live` (`n=48`) | Combined `487` | FSelf (487) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `prod_extract_citations` | 16.17% | 16.17% | 17.07% | 0.88% | 27.34% | 8.21% | 13.33% | 37.50% | 17.66% | 0 |
| `prod_web_crossref` | 21.86% | 21.86% | 23.95% | 13.17% | 35.25% | 12.31% | 20.00% | 41.67% | 23.41% | 91 |
| `base_zs` (30B-A3B, 3s) | 27.94% | 29.84% | 32.14% | 39.93% | 43.88% | 16.58% | 24.76% | 30.56% | 27.52% | 97 |
| Nebius `Nemotron-3.5-Super-VL` (120B) | 67.07% | 69.76% | 71.26% | 75.59% | 77.70% | 59.49% | 65.71% | 68.75% | 66.94% | 31 |
| `upgraded_regex_v3` | 72.46% | 72.46% | 74.85% | 84.96% | 89.93% | 60.00% | 74.29% | 79.17% | 73.51% | 0 |
| `sft_stage1` (Halo SFT, 3s) | 79.74% | 83.13% | 85.93% | 85.85% | 94.48% | 69.23% | 81.90% | 83.33% | 80.56% | 72 |
| **`tuned` (Ours, SFT+DPO, 3s)** | **80.64%** | **83.83%** | **86.23%** | **86.49%** | **95.44%** | **70.09%** | **82.22%** | **83.33%** | **81.25%** | **47** |
| Nebius `DeepSeek-V4.1-Flash` | 84.73% | 85.93% | 86.23% | 91.33% | 89.93% | 81.03% | 88.57% | 93.75% | 86.45% | 6 |
| Nebius `zai-org/GLM-5.4` | 89.82% | 92.52% | 92.81% | 93.52% | 94.24% | 86.67% | 87.62% | 91.67% | 89.53% | 0 |

- **Per-seed stability of `tuned` on `test_gold`:** `80.84%` (seed 42), `80.54%` (seed 43), `80.54%` (seed 44) — `std = 0.17 pp`.
- **Firecrawl live-verified subset of `test_gold` (`204` items × 3 seeds = `612` evals):** `base_zs` **29.90%** → `tuned` **81.86%** (`+51.96 pp`, **88.44%** F1).
- **Paired 95% law-family cluster bootstrap CIs (`test_gold`, 301 families, 5,000 draws):**
  - `tuned` vs `base_zs`: **+52.69 pp** `[+47.60, +57.62]`, `p = 0.00000` (`197W / 137T / 0L`)
  - `tuned` vs `prod_web_crossref`: **+58.78 pp** `[+53.29, +63.91]`, `p = 0.00000` (`199W / 134T / 1L`)
  - `tuned` vs Nebius `Nemotron-3.5-Super-VL` (120B): **+13.57 pp** `[+8.41, +18.88]`, `p = 0.00000` (`67W / 245T / 22L`)
  - `tuned` vs `upgraded_regex_v3`: **+8.18 pp** `[+3.79, +12.54]`, `p = 0.00020` (`42W / 277T / 15L`)
  - `tuned` vs `sft_stage1`: **+0.90 pp** `[-0.10, +2.08]`, `p = 0.05080` (`7W / 323T / 4L`; also cuts broken self-links on `combined_487` by `-34.7%`, from `72 → 47`, and `1 → 0` on `firecrawl_live`).

### 3.3 Zero Catastrophic Forgetting: 100 General Controls (3 Seeds = 300 Evals/Arm)

| Control Suite | Untouched Base (`base_zs`) | Stage-1 SFT (`sft_stage1`) | **Ours (`tuned`)** | Delta vs Base |
|---|---:|---:|---:|---:|
| `fresh/tools` (20×3) | 98.33% | 98.33% | **100.00%** | +1.67 pp |
| `general/instructions` (20×3) | 75.00% | 78.33% | **76.67%** | +1.67 pp |
| `general/knowledge` (20×3) | 96.67% | 98.33% | **100.00%** | +3.33 pp |
| `general/math` strict / extracted (20×3) | 85.00% / 85.00% | 85.00% / 85.00% | **85.00% / 85.00%** | +0.00 pp |
| `general/tools` (20×3) | 100.00% | 100.00% | **100.00%** | +0.00 pp |
| **Overall Pooled Controls (300 evals)** | **91.00%** | **92.00%** | **92.33%** | **+1.33 pp** |

### 3.4 Honest Pasal.id Production Replay (`228,681` Live-Exported Works, `test_gold` seed 42)
Replayed offline against Pasal.id's unchanged `WorkIndex.resolve()` loaded with our live read-only snapshot of **228,681** works (expanded from the earlier 226,798 reference snapshot as new 2026 regulations were indexed):

| System | TgtVal/1k | CatTgt/1k | FullVal/1k | Op/1k | CatEx/1k | Unsafe/1k | FSelf/1k | Est. $/1k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prod_extract_citations` | 458.1 | 455.1 | 15.0 | 0.0 | 15.0 | 65.9 | 0.0 | $0.0000 |
| `prod_web_crossref` | 1,050.9 | 751.5 | 314.4 | 0.0 | 26.9 | 847.3 | 164.7 | $0.0000 |
| `nemotron_base_zs` | 1,239.5 | 529.9 | 1,110.8 | 95.8 | 440.1 | 431.1 | 18.0 | $1.6724 |
| `nebius_super_vl_120b` | 2,239.5 | 997.0 | 2,215.6 | 254.5 | 985.0 | 494.0 | 12.0 | $0.3986 |
| `upgraded_regex_v3` | 2,332.3 | 949.1 | 2,308.4 | 200.6 | 931.1 | 227.5 | 0.0 | $0.0000 |
| **`nemotron_tuned`** | **2,523.9** | **1,000.0** | **2,470.1** | **236.5** | **964.1** | **185.6** | **9.0** | **$1.2838** |
| **`nemotron_tuned_hybrid`** *(7.5% trivial-zero bypass)* | **2,523.9** | **1,000.0** | **2,470.1** | **236.5** | **964.1** | **185.6** | **9.0** | **$1.1877** |

*(Throughput cost reflects HF Transformers BF16 `batch_size=48` with `torch._grouped_mm` at `$4.50/hr` H200; vLLM continuous batching would further lower `$/1k`.)*

### 3.5 Best Use of Nebius (`partner_tracks: [nebius]`): Token Factory + Tavily
1. **Nebius Token Factory Cross-Scale Verification & Selective Escalation:**
   - Logged **2,097 / 2,097 HTTP 200** calls (**0 errors**, **0 retries**, **6.92M tokens** (`6,918,527`), **~$3.57 est. total**) across `nvidia/Nemotron-3.5-Super-VL` (699 reqs, ~$1.49), `deepseek-ai/DeepSeek-V4.1-Flash-1017` (699 reqs, ~$0.67), and `zai-org/GLM-5.4` (699 reqs, ~$1.42).
   - Pre-registered exclusively on 2025 `dev_gold` (`n=212`, ZERO 2026 tuning): escalate ONLY clauses where `section == pasal_perubahan` or any deterministic quote-grounding gate fails (`14.6%` on dev; `17.1%` on `test_gold`; `12.4%` on `reserve_gold`; `12.5%` on `firecrawl_live`; `15.6%` across all 487).
   - **2026 Held-Out Selective Escalation Results (retaining 82.9%–87.6% of articles 100% locally):**
     - `Ours + Nebius DeepSeek-V4.1-Flash`: `test_gold` **80.84% → 87.13%** (**+6.29 pp**, 25W/4L, **93.09% F1** — beats 100%-cloud DeepSeek-V4.1-Flash 84.73% at 17.1% of cloud traffic!), `reserve_gold` **82.86% → 88.57%** (`+5.71 pp`, 6W/0L), `firecrawl_live` **85.42% → 91.67%** (`+6.25 pp`, 3W/0L), combined 487 **87.89%** (6 broken self-links). Cross-model agreement precision: **98.01%–100.00%**; local error capture recall: **92.2%–100.0%**.
     - `Ours + Nebius GLM-5.4`: `test_gold` **80.84% → 88.32%** (**+7.49 pp**, 27W/2L, **93.29% F1**, **0** broken self-links), `reserve_gold` **82.86% → 86.67%** (`+3.81 pp`, 4W/0L, **0** broken self-links), `firecrawl_live` **85.42% → 85.42%** (1W/1L, **0** broken self-links), combined 487 **87.68%** with **0 broken self-links across all 487 unseen 2026 articles**. Agreement precision: **97.56%–98.11%**.
     - Even escalating only 17.1% to the weaker 120B sibling (`Nemotron-3.5-Super-VL`, 67.07% standalone) lifts `test_gold` **80.84% → 83.23%** (`+2.40 pp`, 13W/5L) and `reserve_gold` **82.86% → 85.71%** (`+2.86 pp`, 3W/0L).
2. **Tavily Official `*.go.id` Last-Mile Citation Resolver (`tavily_resolve.py`):**
   - Against Pasal.id's 228,681-work catalog on `test_gold`, 344/500 grounded external mentions resolve immediately, while 43 mentions across 29 unique statutes return `not_found`.
   - Using strict pre-`tentang` header matching + URL slug conflict guards restricted to `include_domains: ["go.id"]`, Tavily live-resolves **14/29 unique statutes (18/43 mentions, 41.9% recovery)** in **8.35 seconds** using **29 Tavily credits** with **14/14 (100%) verified official URLs** across `peraturan.bpk.go.id` (8), `jdih.kemenkeu.go.id` (4), `ojk.go.id` (1), and `jdih.sukoharjokab.go.id` (1) — including brand-new 2026 `PMK No. 60 Tahun 2026`, `POJK No. 40 Tahun 2024`, and historical `UU No. 17 Tahun 1950`.

---

## 4. Error Taxonomy & Honest Limitations

- **Remaining misses on `test_gold` seed 42 (64 / 334 items):** `missed_or_extra_target` (38), `evidence_quote_only` (11 — right semantic links, minor verbatim quote trim; accounts for the 83.83% SemEM vs 80.64% GrndEM gap), `relation_only` (6), `false_self_link` (4), `issuer_only` (3), and `invalid_json` (2). Zero duplicate `mencabut` + `menyatakan_tidak_berlaku` errors.
- **Portable LoRA vs Full Expert LoRA trade-off:** Targeting `[q_proj, k_proj, v_proj, o_proj, in_proj]` keeps our release compact (**53.2 MB** stock PEFT) and cleared the 80% dev gate (82.55%), leaving routed MoE MLP experts frozen. Unfreezing routed experts via full expert LoRA (`merge_expert_lora_on_save: true`) could potentially narrow the remaining gap to 100%-cloud `GLM-5.4` (89.82%), at the cost of a ~59 GB full-weight checkpoint.
- **Eval gold provenance:** Held-out labels combine unanimous 3-family open-weight consensus with deterministic-gate-checked blinded adjudication; formal blind grading by Indonesian legal counsel remains future work.
- **Standalone serving throughput:** Our measured `$1.28/1k` (`$1.19/1k` hybrid) reflects HF Transformers BF16 inference with `torch._grouped_mm` inside `hopper-1.3.1`; we did not run a separate vLLM continuous-batching benchmark for Nemotron.

---

## 5. Platforms Used

| Platform | Claimed in `partner_tracks`? | What Ran There, How Much, and Why |
|---|---|---|
| **White Circle Halo 1.3.1** (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`) | Framework | Ran 100% of Nemotron-3.5-Lightning training (`sft.py`, `merge_peft_adapters.py --streaming`, `dpo.py` with `ep=1`, `use_grouped_gemm: true`) and matched 3-seed evaluation. |
| **Nebius Token Factory** (`https://api.tokenfactory.us-north1.nebius.com/v1/`) | **Yes (`nebius`)** | Ran 2,097 HTTP 200 requests (0 errors, 6.92M tokens, ~$3.57 est.) across `nvidia/Nemotron-3.5-Super-VL`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`, and `zai-org/GLM-5.4` for cross-scale Nemotron benchmarking, disagreement auditing, and dev-calibrated selective hard-clause escalation. |
| **Tavily Search API** | **Yes (`nebius`)** | Ran 29 live official `*.go.id` searches on `test_gold` (29 credits, 8.35s; plus 32 credits dev validation) recovering 14/29 unindexed statutes (41.9% of unindexed mentions) to verified government portals. |
| **Hugging Face Jobs** (1× H200) | No | Ran 10-step smoke tests (`6b1ec4df83f78225c4a2ca3e`), the full unbroken 81.3-min single-job SFT + Balanced DPO training (`6b1ec6f9cc12545d6566d221`), Gate 1 5-arm `dev_gold` selection (`6b1eda7683f78225c4a2dec7`), and the 3.0× `torch._grouped_mm` decode benchmark (`6b1ee8bc83f78225c4a2eae2`). |
| **Modal** (1× H200 Sandbox) | **No** *(explicitly NOT claimed)* | Used strictly as overflow 1× H200 compute after HF Jobs pre-paid credits ran out, running the single-job matched 3-seed 2026 evaluation (`sb-3zMMfJTA6ENK3R2cXCT7sd`, `6,099.9s`, `~$7.69`) inside the identical `public.ecr.aws/whitecircle/halo:hopper-1.3.1` image. Full ledger in `results/nemotron_compute_ledger.json`. |

---

## 6. How to Reproduce

```bash
# 1. End-to-end Halo 1.3.1 SFT + streaming merge + Balanced DPO + exact r=64 PEFT stacking (~81 min on 1x H200)
bash competition/pasal_crossref/train.sh

# 2. Matched 3-seed evaluation across all 487 unseen 2026 articles + 100 controls (uses 3.0x torch._grouped_mm)
bash competition/pasal_crossref/evaluate.sh
MODEL_ID=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 bash competition/pasal_crossref/evaluate.sh

# 3. Run Nebius Token Factory verification & Tavily official .go.id resolution
python3 competition/pasal_crossref/nebius_verify.py --gold test=test_gold.jsonl --model nvidia/Nemotron-3.5-Super-VL --out-dir /tmp/nebius_out
python3 competition/pasal_crossref/nebius_escalation_audit.py --gold test=test_gold.jsonl --local-preds /tmp/tuned.jsonl --verifier-preds /tmp/nebius_ds.jsonl --verifier-name deepseek-ai/DeepSeek-V4.1-Flash-1017 --out /tmp/esc.json
python3 competition/pasal_crossref/tavily_resolve.py --gold test_gold.jsonl --preds /tmp/tuned.jsonl --pasal-repo <PASAL_REPO> --catalog-jsonl <SLIM_CATALOG> --out /tmp/tavily.json
```

---

## 7. Third-Party Materials

- **Base model:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (NVIDIA Open Model License / Hugging Face Hub).
- **Training framework & container:** White Circle Halo 1.3.1 (`https://github.com/whitecircle/halo`, `public.ecr.aws/whitecircle/halo:hopper-1.3.1`).
- **Frozen training & evaluation datasets:** `ilhamfp/PasalCrossRef-Train-ID` (synthesized via open-weight consensus from `mistralai/Mistral-Small-3.2-24B-Instruct-2506`, `google/gemma-4-26b-a4b-it`, and `openai/gpt-oss-20b` on public Indonesian statutory texts) and `ilhamfp/PasalCrossRef-Bench-2026` (public 2026 Indonesian regulations).
- **Cloud verification models & search:** `nvidia/Nemotron-3.5-Super-VL`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`, and `zai-org/GLM-5.4` via Nebius Token Factory; live `.go.id` lookups via Tavily Search API.
