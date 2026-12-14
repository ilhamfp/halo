# PasalCrossRef-Gemma — Connecting Indonesia's 226,798 Laws with Gemma-4-E4B on Modal

## Track

- **Track:** `ft-gemma` (Best Gemma Post-Training)
- **Model:** `google/gemma-4-E4B-it`
- **Best-use tracks:** `modal` (Best Use of Modal)
- **Team lead: @ilhamfp** · **Platform:** [Pasal.id](https://pasal.id)
- **Branch:** `pasal-gemma-crossref` (`base_commit: b9da225f323f6deb8153d9db6b7fc401abca8b73`, White Circle Halo 1.3.1)
- **Released Stacked `r=96` LoRA Adapter (`399.3 MiB` BF16):** https://huggingface.co/ilhamfp/Pasal-CrossRef-Gemma-4-E4B
- **Interactive Track Space:** https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Gemma
- **Flagship Cross-Model Explorer:** https://huggingface.co/spaces/ilhamfp/PasalCrossRef
- **Live Modal-Backed Web Demo:** https://pasal.id/rujukan-ai ([English](https://pasal.id/en/rujukan-ai))
- **X Launch Post:** https://x.com/ilhamfputra/status/2132339178637811716
- **Datasets & Full Report:** [Training (`<=2024`)](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID) · [Unseen 2026 Bench](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026) · [WRITEUP.md](pasal_crossref/WRITEUP.md)

---

## Why `ft-gemma` + `modal` Deserves to Win

We operate **[Pasal.id](https://pasal.id)**, a live production Indonesian legal platform serving **tens of thousands of daily visitors** browsing **226,798 public regulations** (with live inference running today at **[pasal.id/rujukan-ai](https://pasal.id/rujukan-ai)** on Modal serverless L40S). Indonesian statutes constantly cite, amend, and repeal one another, but our legacy web regex missed over half of valid links, emitted **164.7 broken self-links per 1,000 articles**, and found **zero** repeal or amendment links.

![What a legal cross-reference looks like across Pasal.id's 226,798 laws](pasal_crossref/assets/fig1_problem_pdf_web.png)

In **one unbroken 66.9-minute Modal `1× H200` run costing `$7.13` all-in** (`sb-6jzrRddlYvHf95BbOYSu0X`, White Circle Halo 1.3.1), we post-trained edge-class **`google/gemma-4-E4B-it`** strictly on laws enacted up to 2024 (zero proprietary/adjudicator training labels) using Stage-1 SFT (`r=64`) → local NVMe merge → Stage-2 Balanced DPO (`r=32`), then algebraically stacked both stages into **one portable `399.3 MiB` `r=96` PEFT adapter** (`40×` smaller than 16 GB weights, GPU-verified `max_delta_abs_diff = 9.31e-10`).

1. **Massive `+54.39 pp` leap on an edge-class 4B-effective Gemma model:** On `334` unseen 2026 articles (`301` families, 3 matched seeds), full-article grounded exact match surges from **31.84% → 86.23%** (`95% CI [+49.04, +59.64]`, `192W/141T/1L`), with **90.30% F1**, **78.46% Hard EM**, **84.76% reserve EM** (`n=105`), and **87.50% live BPK PDF EM** (`n=48`). Stage-2 Balanced DPO delivers a statistically significant **+1.40 pp** (`p = 0.0208`) over Stage-1 SFT—beating `6.5×` larger same-family `Gemma-4-26B-A4B` by **+14.07 pp**, `8×` larger `Qwen3-32B` by **+33.53 pp**, hand-tuned regex by **+13.77 pp**, and sibling `Pasal-CrossRef-Qwen3-4B` by **+1.00 pp** on `test_gold` (**+2.08 pp** on live PDFs).
2. **Net-positive general-skill retention (`+0.67 pp` across 5 control buckets, 300 runs):** Preserves **100.0%** `general/tools`, **70.0% / 70.0%** `general/math` (zero drop), improves `general/instructions` **86.7% → 90.0%** (`+3.3 pp`) and `general/knowledge` **86.7% → 91.7%** (`+5.0 pp`), with `fresh/tools` at **95.0%** (`-5.0 pp`).
3. **End-to-end Modal lifecycle — training → evaluation → vLLM serving → live production web app:** Every GPU minute ran on Modal (`$7.13` training, `$9.31` matched 3-seed eval, head-to-head H200 vLLM serving reaching **19.34 articles/sec** at **`$0.0717/1k` GPU-only / `$0.0918/1k` all-in** with `0.00 pp` drift), plus **live Modal serverless L40S inference** powering [pasal.id/rujukan-ai](https://pasal.id/rujukan-ai) in production today.

![Accuracy jump on unseen 2026 Indonesian regulations](pasal_crossref/assets/fig3_improvement_chart.png)

![Production impact on Pasal.id's 226,798-law catalog](pasal_crossref/assets/fig4_production_impact.png)

![How we built PasalCrossRef-Gemma end to end with Halo 1.3.1 on Modal H200](pasal_crossref/assets/fig5_halo_pipeline.png)

---

## Result

Single-job matched Modal `1× H200` evaluation (`sb-PZd2t7BJ8kP9gFo4w55zi2`, `halo:hopper-1.3.1`, BF16, Halo `#411` per-tower SDPA/eager audio dict, stock E4B chat template, `batch_size=32`, seeds `42/43/44`, `temp=0.2, top_p=0.95, top_k=64, max_new_tokens=2048`) across **487 post-cutoff 2026 articles (`416` disjoint families)** and **100 unrelated controls**:

| System | Test EM (`n=334`) | Test SemEM | Test F1 | Hard EM | Reserve (`n=105`) | Live BPK PDF (`n=48`) | Combined 487 | False Self / 487 (mean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pasal.id old batch regex (`extract_citations.py`) | 16.17% | 16.17% | 0.88% | 8.21% | 13.33% | 37.50% | 17.66% | 0.0 |
| Pasal.id current web regex (`crossref.ts`) | 21.86% | 21.86% | 13.17% | 12.31% | 20.00% | 41.67% | 23.41% | 91.0 |
| Untouched `Gemma-4-E4B-it` (matched, 3s) | 31.84% | 35.03% | 53.43% | 23.93% | 34.92% | 54.17% | 34.70% | 5.7 *(17/3s)* |
| `GPT-OSS-20B` (zero-shot) | 45.81% | 47.90% | 37.63% | 29.74% | 48.57% | 58.33% | 47.64% | 2.0 |
| `Qwen3-32B` (8× larger, zero-shot) | 52.69% | 59.28% | 68.63% | 41.03% | 56.19% | 60.42% | 54.21% | 49.0 |
| `Mistral-Small-3.2-24B` (6× larger, zs) | 67.37% | 74.25% | 78.73% | 56.92% | 71.43% | 77.08% | 69.20% | 61.0 |
| `Gemma-4-26B-A4B` (6.5× larger same family, zs) | 72.16% | 77.84% | 80.89% | 60.51% | 80.00% | 81.25% | 74.74% | 17.0 |
| Hand-tuned `upgraded_regex_v3` | 72.46% | 72.46% | 84.96% | 60.00% | 74.29% | 79.17% | 73.51% | 0.0 |
| Halo 1.3.1 Stage-1 SFT (`r=64`, 3s) | 84.83% | 87.53% | 89.57% | 76.58% | 85.40% | 86.81% | 85.15% | 26.0 *(78/3s)* |
| `Pasal-CrossRef-Qwen3-4B` (`ft-hf` sibling, 3s) | 85.23% | 88.52% | 92.06% | 76.92% | 92.38% | 85.42% | 86.79% | 0.0 |
| **Pasal-CrossRef-Gemma-4-E4B (Stacked `r=96`, 3s)** | **86.23%** | **88.52%** | **90.30%** | **78.46%** | **84.76%** | **87.50%** | **86.04%** | **28.0 *(84/3s)*** |
| Modal H200 vLLM Dynamic LoRA / NVMe Merged (1s) | 85.93% | 88.32% | 89.94% / 89.75% | 77.95% | 85.71% | 87.50% | 86.04% | 23.0 / 24.0 |

- **Pasal.id `226,798`-law catalog replay (`test_gold`, seed 42):** `2,595.8` target-valid links/1k (`2.5×` web regex), `1,000.0` clickable catalog targets/1k, `257.5` operative repeal/amend links/1k (vs `0` today), unsafe wrong links cut **-84.5%** (`847.3 → 131.7/1k`), broken self-links cut **-90.9%** (`164.7 → 15.0/1k`).
- **General controls (100 prompts × 3 seeds):** `general/tools` **100.0%**, `general/instructions` **90.0%** (`+3.3 pp`), `general/knowledge` **91.7%** (`+5.0 pp`), `general/math` **70.0% strict / 70.0% extracted** (`0.0 pp` drop), `fresh/tools` **95.0%** (`-5.0 pp`).

---

## Platforms used

- **Modal (`partner_tracks: [modal]`) — 100% of GPU training, evaluation, benchmarking, and live serverless web deployment:**
  - **Training Sandbox (`sb-6jzrRddlYvHf95BbOYSu0X`, `1× H200` 141 GB, `66.9 min`, `$7.13` all-in):** Single unbroken Halo 1.3.1 run directly inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1` with Modal Volume v2 (`pasal-gemma-crossref-vol`, zero custom Docker builds): Stage-1 SFT `r=64` → local NVMe merge → Stage-2 Balanced DPO `r=32` → exact stacked `r=96` PEFT verification (`max_delta = 9.31e-10`).
  - **Matched Evaluation & Ablation Sandboxes (`1× H200`):** 5-step smoke + GPU parity (`sb-hDcn8sJ8mB650nmWgQgC56`, `$0.21`), 2025 dev 3-arm selection (`sb-fDjJQflimDTjG4jz32Re4N`, `54.3 min`, `$5.79`), official single-job matched 3-seed 2026 base-vs-tuned eval (`sb-PZd2t7BJ8kP9gFo4w55zi2`, `87.4 min`, `$9.31`), and Stage-1 SFT ablation (`sb-GQXVBScBOA6Noej0pt3If0`, `34.2 min`, `$3.64`).
  - **Head-to-Head Modal vLLM Serving Benchmark (`halo:vllm-0.32.0-1.3.1`, `1× H200`):** Dynamic `r=96` LoRA (`sb-A1ZjF8GTyYhzzk8FvNO5jd`, `7.11 art/s`, `$0.1950/1k` GPU-only) vs 10s pure-safetensors NVMe shard-folded merged serving (`sb-Hb2qmIox8wIm2ERoH000F8`, **`19.34 articles/sec`**, `5,866.4 output tok/s`, **`$0.0717/1k` GPU-only / `$0.0918/1k` all-in**, `0.00 pp` drift across all 487 2026 items).
  - **Live Serverless Production Deployment (`L40S`):** Modal serverless vLLM on L40S powers [pasal.id/rujukan-ai](https://pasal.id/rujukan-ai) ([EN](https://pasal.id/en/rujukan-ai)), allowing anyone to paste a `.go.id` URL or upload a statutory PDF for real-time grounded cross-reference extraction.
  - **Itemized Receipt Ledger & Runner:** `10` total H200 Sandboxes (`7` completed, `3` early smoke/diagnostic), `270.93` GPU min (`$22.53` GPU-only / `$28.85` all-in) logged in [modal_cost_ledger.json](pasal_crossref/results/modal_cost_ledger.json); reproducible via [modal_runner.py](pasal_crossref/modal_runner.py).
- **White Circle Halo 1.3.1 (`hopper-1.3.1` & `vllm-0.32.0-1.3.1`):** Official SFT/DPO/merge scripts, `#411` Gemma-4 audio-tower fix, and vLLM serving container.
- **Hugging Face Hub:** Hosts frozen datasets, base checkpoint, released stacked `r=96` adapter (`ilhamfp/Pasal-CrossRef-Gemma-4-E4B`), track Space (`PasalCrossRef-Gemma`), and flagship explorer (`PasalCrossRef`).
- **Upstream benchmark provenance (disclosed; NOT claimed in `partner_tracks`):** Frozen shared V3 datasets were originally built upstream using Firecrawl v2 and open-weight teacher consensus on HF Jobs; this submission claims strictly `modal`.

---

## How to reproduce

Runs on **1× H200** inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (**~42 min** per 3-seed eval arm; **~67 min** for full SFT + DPO + stacked `r=96` training):

```bash
# Single-command SHA-256 verified 3-seed reproduction (exact run.command in submission.yaml, ~42 min)
bash -c 'curl -fsSL https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Gemma/resolve/add48544203178af80517ad49d9b88db36119f3e/reproduce.pyz -o /tmp/pasal_gemma_reproduce.pyz && echo "063d74bdec9ced1508a9c864cfa6965610ed5aa89a557179b046e2cede7d943b  /tmp/pasal_gemma_reproduce.pyz" | sha256sum -c - && python3 /tmp/pasal_gemma_reproduce.pyz'

# Or run training (~67 min) & matched evaluation directly from branch pasal-gemma-crossref:
bash competition/pasal_crossref/train.sh
bash competition/pasal_crossref/evaluate.sh
MODEL_ID=google/gemma-4-E4B-it bash competition/pasal_crossref/evaluate.sh

# Or launch directly on Modal 1x H200 Sandboxes (train / eval / vllm):
MODAL_IMAGE_BUILDER_VERSION=2025.06 python3 competition/pasal_crossref/modal_runner.py train --run-name full_e4b_v1 --out-dir ./modal_out/train
```

## What it builds on

- White Circle Halo 1.3.1: https://github.com/whitecircle/halo
- Base model (Gemma Terms of Use): https://huggingface.co/google/gemma-4-E4B-it
- Frozen datasets: https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID · https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026
- Open-weight training consensus teachers: `mistralai/Mistral-Small-3.2-24B-Instruct-2506`, `google/gemma-4-26b-a4b-it`, `openai/gpt-oss-20b`
- Modal serverless `1× H200` Sandboxes & `L40S` vLLM production serving: https://modal.com

## Limits

- **False self-links in nested quoted amendments:** While broken self-links drop **90.9%** vs Pasal.id's legacy web regex (`164.7 → 15.0/1k` post-gate on `test_gold` replay), fine-tuning increased raw false self-links relative to untouched base (`5.7 → 28.0` per 487 articles, `84` across 3 seeds), concentrated in `hard:pasal_perubahan_quoted_ref` (`28.3%` EM). Deterministic `check_evidence()` gating and self-link filtering remain mandatory before auto-publishing.
- **Gold label provenance & human IAA:** `83.4%` (`406/487`) of 2026 gold labels derive from 3-teacher open-weight consensus (`37.8%`) or blinded pick (`45.6%`, including same-family `Gemma-4-26B-A4B`); the non-consensus `blinded_adj:custom` slice (`n=61` on `test_gold`, where the 3 teachers score `0.0–4.9%` EM and base E4B scores `6.56%`) provides strong non-circular validation (`40.98%` EM / `75.01%` F1, `+34.4 pp` over base, `+36.1–41.0 pp` over teachers). Independent Indonesian lawyer IAA is pending.
- **License & adapter footprint:** Released adapter (`399.3 MiB` BF16 across 258 `language_model` projections) inherits `google/gemma-4-E4B-it`'s Gemma Terms of Use; Halo 1.3.1's `use_chunked_dpo_logprobs` refuses PEFT/multimodal composites, so Stage-2 DPO ran standard Halo PEFT DPO with `gradient_checkpointing`.

## Acknowledgment

- Rules read and accepted by: `@ilhamfp`, 2026-12-14
