# PasalCrossRef-Nemotron — Grounded Indonesian Statutory Cross-References with a 53 MB Hybrid Mamba-MoE Adapter + Nebius & Tavily

## Track & Links

- **Track:** `ft-nemotron` · **Best-use partner track:** `nebius` (**Nebius Token Factory + Tavily**)
- **Model:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`nemotron_h` hybrid Mamba-2 + MoE + Attention, 31.6B total / 3B active)
- **Team lead:** `@ilhamfp` · **Final branch:** `pasal-nemotron-crossref`
- **Released Adapter (53.2 MB exact stacked `r=64` PEFT, Apache-2.0):** https://huggingface.co/ilhamfp/Pasal-CrossRef-Nemotron-3.5-Lightning
- **Interactive Track Space (487-Article 2026 Explorer, no sign-in):** https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Nemotron
- **Flagship Cross-Track Explorer:** https://huggingface.co/spaces/ilhamfp/PasalCrossRef
- **Live Production Demo on Pasal.id:** https://pasal.id/rujukan-ai ([Pasal.id](https://pasal.id), indexing 228,681 Indonesian regulations)
- **X Post:** https://x.com/ilhamfputra/status/2132339178637811716
- **Datasets:** [Training (`<=2024`, 0% Nemotron teachers)](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID) · [Unseen 2026 Benchmark (`n=487`)](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026)
- **Full Technical Report:** [WRITEUP.md](pasal_crossref/WRITEUP.md)

---

## Executive Case: Why This Wins `ft-nemotron` + `nebius`

| Dimension | Headline Verified Result | Why It Matters |
|---|---|---|
| **Unseen 2026 Accuracy (`test_gold`, 3 seeds)** | **27.94% → 80.64% EM (`+52.69 pp`)**, **86.49% F1**, **95.44% RepEM**, **70.09% HardEM** | Zero regressions (`197W / 137T / 0L`, CI `[+47.60, +57.62]`); **82.22%** reserve, **83.33%** live BPK PDFs (0 broken self-links), **81.25%** across all **487** post-cutoff 2026 articles. |
| **David vs. Goliath (4× Larger Sibling)** | Beats **120B `Nemotron-3.5-Super-VL`** (**67.07%**) by **+13.57 pp** (`p=0.00000`) | Also beats hand-tuned `upgraded_regex_v3` (**72.46%**) by **+8.18 pp** (`p=0.00020`) and surpasses 100%-cloud `DeepSeek-V4.1-Flash` (**91.53%**) & `GLM-5.4` (**94.71%**) on everyday articles (**95.59%** RepEM across 487). |
| **Zero Circularity & 53.2 MB Portability** | **0% NVIDIA/Nemotron** teachers · **53.2 MB** exact stacked `r=64` PEFT (`1,180×` smaller than 63 GB base) | Trained strictly on `<=2024` 3-family open-weight consensus via Halo 1.3.1 (`1× H200`, `81.3 min`); reloads in stock `PeftModel` in **12.7s** with `+3.78 pp` native router-bias discovery & `3.0×` `torch._grouped_mm` decode. |
| **Zero Catastrophic Forgetting** | Pooled general controls **IMPROVED 91.00% → 92.33% (`+1.33 pp`)** across all 5 buckets (300 evals) | Zero regressions in any suite: `fresh/tools` **100%**, `general/tools` **100%**, `general/knowledge` **100%**, `general/math` **85.0%**, `general/instructions` **76.7%**. |
| **Best Use of Nebius + Tavily (`nebius`)** | **88.32% hybrid EM** (`+7.49 pp`, **0 broken self-links across 487**!) at **17.1%** escalation + **41.9%** Tavily `.go.id` recovery | Keeps **82.9%–87.6%** of articles local; escalates only dev-calibrated hard clauses to **Nebius Token Factory** (`2,097/2,097` HTTP 200, 0 errors, 6.92M tok, ~$3.57); **Tavily** recovers **14/29** unindexed statutes (`18/43` mentions) live to `*.go.id` in **8.35s** (29 credits, 0 false positives). |

---

## The Problem & Three Nemotron-3.5-Lightning Engineering Discoveries

We operate **[Pasal.id](https://pasal.id)**, a live production Indonesian legal platform serving **tens of thousands of daily visitors** browsing **228,681 public regulations** (try the live extractor at **[pasal.id/rujukan-ai](https://pasal.id/rujukan-ai)**). Every Indonesian statute constantly cites, amends, or repeals other statutes. Pasal.id's legacy regex linker (`crossref.ts`) missed over half of valid citations, emitted **164.7 broken self-links per 1,000 articles** whenever an amending clause quoted an external provision, and detected **zero** amendment or repeal actions.

![Why linking Indonesia's 228,681 laws breaks pattern-matching rules](pasal_crossref/assets/fig1_problem_pdf_web.png)

Using **White Circle Halo 1.3.1** (`hopper-1.3.1`) on a single H200 GPU (`ep=1`, `use_grouped_gemm: true`, Stage-1 SFT + streaming NVMe merge + Stage-2 Balanced DPO), we turned **`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`** into a portable legal cross-reference specialist and uncovered three hybrid Mamba-2 + MoE findings:

1. **Exact 53.2 MB Portable Stacked PEFT (`r=64`, avoids `peft#4254`):** Targeting `[q_proj, k_proj, v_proj, o_proj, in_proj]` (skipping `conv1d` and Mamba `out_proj`) mathematically stacks Stage-1 SFT (`r=32`) and Stage-2 Balanced DPO (`r=32`) into one **53.2 MB** `r=64` adapter (`1,180×` smaller than 63 GB base weights; `0.05 GB` vs `59 GB` full-expert merge) that reloads cleanly in stock `PeftModel.from_pretrained` in **12.65s**.
2. **Native MoE Router Bias Discovery (`+3.78 pp` on `dev_gold`):** When routed MoE experts stay frozen under portable LoRA, preserving the base model's pretrained `e_score_correction_bias` at inference outperformed overriding Halo's `router_balancing_biases.pt` sidecar (**82.55%** vs **78.77%** on 2025 `dev_gold`), making zero-sidecar stock `PeftModel` both simpler and more accurate.
3. **3.0× Decode Speedup via Pure PyTorch `torch._grouped_mm`:** Replacing `transformers`' Python per-expert loop across all 23 `NemotronHExperts` layers in place (0 extra VRAM, zero Halo runtime dependency) cuts `bs=48` 128-tok decode from **19.49s → 6.55s** (**2.98×**) inside `hopper-1.3.1`.

![Gate 1 dev selection and Nemotron Halo 1.3.1 engineering](pasal_crossref/assets/fig2_nemotron_architecture_lora.png)

---

## Verified 2026 Benchmark & Zero-Forgetting Controls

All three local Nemotron arms (`base_zs`, `sft_stage1`, `tuned`) ran sequentially in one matched `1× H200` `hopper-1.3.1` container across **487 unseen post-cutoff 2026 articles** (`416` disjoint law families, 3 seeds `42/43/44`, `std = 0.17 pp` on `test_gold`) plus **100 general controls** (300 evals/arm).

![Unseen 2026 benchmark accuracy comparison](pasal_crossref/assets/fig3_2026_benchmark_comparison.png)

| System | Test EM (`n=334`) | Test SemEM | Test F1 | RepEM | HardEM | Reserve (`n=105`) | Live BPK PDF (`n=48`) | Combined 487 | Broken Self-Links |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pasal.id old batch regex (`extract_citations.py`) | 16.17% | 16.17% | 0.88% | 27.34% | 8.21% | 13.33% | 37.50% | 17.66% | 0 |
| Pasal.id current web regex (`crossref.ts`) | 21.86% | 21.86% | 13.17% | 35.25% | 12.31% | 20.00% | 41.67% | 23.41% | 91 |
| Untouched `Nemotron-3.5-Lightning` 30B (3s) | 27.94% | 29.84% | 39.93% | 43.88% | 16.58% | 24.76% | 30.56% | 27.52% | 97 |
| Nebius `Nemotron-3.5-Super-VL` 120B (4× larger) | 67.07% | 69.76% | 75.59% | 77.70% | 59.49% | 65.71% | 68.75% | 66.94% | 31 |
| Hand-tuned `upgraded_regex_v3` | 72.46% | 72.46% | 84.96% | 89.93% | 60.00% | 74.29% | 79.17% | 73.51% | 0 |
| Halo 1.3.1 Stage-1 SFT Only (3s) | 79.74% | 83.13% | 85.85% | 94.48% | 69.23% | 81.90% | 83.33% | 80.56% | 72 |
| **Pasal-CrossRef-Nemotron-3.5-Lightning (Ours, 3s)** | **80.64%** | **83.83%** | **86.49%** | **95.44%** | **70.09%** | **82.22%** | **83.33%** | **81.25%** | **47** |
| Nebius `DeepSeek-V4.1-Flash` (100% cloud) | 84.73% | 85.93% | 91.33% | 89.93% | 81.03% | 88.57% | 93.75% | 86.45% | 6 |
| **Ours + Nebius DeepSeek-V4.1 Escalation (17.1% hard)** | **87.13%** | **88.02%** | **93.09%** | — | — | **88.57%** | **91.67%** | **87.89%** | **6** |
| **Ours + Nebius GLM-5.4 Escalation (17.1% hard)** | **88.32%** | **89.22%** | **93.29%** | — | — | **86.67%** | **85.42%** | **87.68%** | **0** |
| Nebius `zai-org/GLM-5.4` (100% frontier cloud) | 89.82% | 92.52% | 93.52% | 94.24% | 86.67% | 87.62% | 91.67% | 89.53% | 0 |

*(3-seed arms pool `487 × 3 = 1,461` predictions for Broken Self-Links; single-seed cloud, regex, and seed-42 selective-escalation rows cover `487` predictions; selective escalation routes `57/334 = 17.1%` on `test_gold` and `76/487 = 15.6%` overall.)*

**Zero Catastrophic Forgetting (`100` Unrelated General Controls × 3 Seeds = `300` Evals/Arm):**

| Control Bucket | Untouched Base (`base_zs`) | Stage-1 SFT | **Ours (`tuned`)** | Delta vs Base |
|---|---:|---:|---:|---:|
| `fresh/tools` (60) | 98.33% | 98.33% | **100.00%** | **+1.67 pp** |
| `general/instructions` (60) | 75.00% | 78.33% | **76.67%** | **+1.67 pp** |
| `general/knowledge` (60) | 96.67% | 98.33% | **100.00%** | **+3.33 pp** |
| `general/math` strict (60) | 85.00% | 85.00% | **85.00%** | **+0.00 pp** |
| `general/tools` (60) | 100.00% | 100.00% | **100.00%** | **+0.00 pp** |
| **Pooled All 5 Buckets (300)** | **91.00%** | **92.00%** | **92.33%** | **+1.33 pp** |

---

## Best Use of Nebius (`nebius`): Confidence-Gated Escalation + Tavily `.go.id` Recovery

Rather than burning cloud tokens on every article, we built a **two-stage production architecture** pairing our local 53.2 MB Nemotron-3.5-Lightning specialist with **Nebius Token Factory** and **Tavily**:

1. **Nebius Token Factory Deterministic Selective Escalation & Cross-Scale Audit (`2,097 / 2,097` HTTP 200, 0 errors, `6.92M` tokens, `~$3.57`):**
   - Calibrated strictly on 2025 `dev_gold` (zero 2026 tuning): retain **82.9%–87.6%** of articles locally and escalate ONLY clauses where `section == pasal_perubahan` or any deterministic quote-grounding gate fails (`17.1%` on `test_gold`, `15.6%` across 487).
   - **Beats 100%-cloud DeepSeek-V4.1-Flash at 17% cloud volume:** Escalating 17.1% to `DeepSeek-V4.1-Flash` lifts `test_gold` **80.84% → 87.13%** (`+6.29 pp`, 25W/4L, **93.09% F1**) and combined 487 to **87.89%** (vs 100%-cloud `84.73%` test / `86.45%` comb-487), with **98.0%–100.0%** cross-model agreement precision and **92.2%–100.0%** error-capture recall.
   - **Near-frontier accuracy with ZERO broken self-links:** Escalating 17.1% to `GLM-5.4` lifts `test_gold` **80.84% → 88.32%** (`+7.49 pp`, 27W/2L, **93.29% F1**) while driving broken self-links to **0 across all 487 unseen 2026 articles**.
   - Also benchmarked the 4× larger sibling `nvidia/Nemotron-3.5-Super-VL` (120B, **67.07%** test EM), proving domain post-training beats 4× parameter scale by **+13.57 pp**.
2. **Tavily Official `*.go.id` Last-Mile Citation Recovery (`29` credits, `8.35s`, `0` false positives):**
   - On Pasal.id's honest **228,681-work** catalog replay, our model boosts valid grounded links **7.9×** (**314.4 → 2,470.1 / 1k**), unlocks **236.5** operative amend/repeal links/1k (vs `0`), and cuts unsafe wrong links **-78.1%** (**847.3 → 185.6 / 1k**) and broken self-links **-94.5%** (**164.7 → 9.0 / 1k**).
   - For the remaining 43 unindexed external mentions (29 unique statutes), `tavily_resolve.py` enforces strict pre-`tentang` header matching + URL-slug conflict guards restricted to `include_domains: ["go.id"]`, recovering **14/29 unique statutes (18/43 mentions, 41.9%)** live to verified government portals (`peraturan.bpk.go.id` 8, `jdih.kemenkeu.go.id` 4, `ojk.go.id` 1, `jdih.sukoharjokab.go.id` 1) including brand-new `PMK No. 60 Tahun 2026`.

![Honest Pasal.id production replay and Tavily official .go.id recovery](pasal_crossref/assets/fig4_pasal_production_and_tavily.png)

![End-to-end Halo 1.3.1 + Nemotron-3.5-Lightning + Nebius + Tavily pipeline](pasal_crossref/assets/fig5_halo_nebius_tavily_pipeline.png)

---

## Platforms Used

| Platform | Claimed in `partner_tracks`? | Role, Verified Volume, and Cost |
|---|---|---|
| **Nebius Token Factory** (`https://api.tokenfactory.us-north1.nebius.com/v1/`) | **Yes (`nebius`)** | **2,097 / 2,097 HTTP 200** calls (0 errors, `6,918,527` tokens / `6.92M`, `~$3.57` est.) across `nvidia/Nemotron-3.5-Super-VL`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`, and `zai-org/GLM-5.4` for cross-scale Nemotron benchmarking, disagreement auditing, and dev-calibrated selective hard-clause escalation. |
| **Tavily Search API** | **Yes (`nebius`)** | **29** live official `*.go.id` queries on `test_gold` (29 credits, `8.35s`, 0 errors; plus 32 credits dev validation) recovering **14/29** unindexed statutes (**41.9%** of unindexed mentions) directly to verified government portals. |
| **White Circle Halo 1.3.1** (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`) | Framework | Ran 100% of Nemotron-3.5-Lightning post-training (`sft.py`, `merge_peft_adapters.py --streaming`, `dpo.py` with `ep=1`, `use_grouped_gemm=true`) and matched 3-seed evaluation. |
| **Hugging Face Jobs** (`1× H200`) | No | Ran 10-step smoke tests (`6b1ec4df83f78225c4a2ca3e`), unbroken 81.3-min single-job SFT + Balanced DPO training (`6b1ec6f9cc12545d6566d221`), Gate 1 5-arm `dev_gold` selection (`6b1eda7683f78225c4a2dec7`), and the 3.0× `torch._grouped_mm` benchmark (`6b1ee8bc83f78225c4a2eae2`). |
| **Modal** (`1× H200` Sandbox) | **No** *(explicitly NOT claimed)* | Overflow `1× H200` compute strictly after HF Jobs credits depleted, running the single-job matched 3-seed 2026 evaluation (`sb-3zMMfJTA6ENK3R2cXCT7sd`, `6,099.9s`, `~$7.69`) inside the identical `hopper-1.3.1` image. Full receipt in [`results/nemotron_compute_ledger.json`](pasal_crossref/results/nemotron_compute_ledger.json). |

---

## How to Reproduce

```bash
# Single command from submission.yaml (run.command) — works on both base_commit and submitted commit (~31 min on 1x H200)
bash -c 'curl -fsSL https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Nemotron/resolve/4da4f106946851dceb33c20ad804ad90f65b73d2/reproduce.pyz -o /tmp/pasal_nemotron_reproduce.pyz && echo "49b6f25a6c9620342a071428ff5f44fbac224eca0471fcebc8ced441d518167a  /tmp/pasal_nemotron_reproduce.pyz" | sha256sum -c - && python3 /tmp/pasal_nemotron_reproduce.pyz'

# Or reproduce full Halo 1.3.1 SFT + Balanced DPO training (~81 min) + 3-seed eval directly on this branch (1x H200, hopper-1.3.1)
bash competition/pasal_crossref/train.sh
bash competition/pasal_crossref/evaluate.sh
MODEL_ID=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 bash competition/pasal_crossref/evaluate.sh

# Reproduce Nebius Token Factory verification, selective escalation audit, & Tavily official .go.id resolution
python3 competition/pasal_crossref/nebius_verify.py --gold test=test_gold.jsonl --model nvidia/Nemotron-3.5-Super-VL --out-dir /tmp/nebius_out
python3 competition/pasal_crossref/nebius_escalation_audit.py --gold test=test_gold.jsonl --local-preds /tmp/tuned.jsonl --verifier-preds /tmp/nebius_ds.jsonl --verifier-name deepseek-ai/DeepSeek-V4.1-Flash-1017 --out /tmp/esc.json
python3 competition/pasal_crossref/tavily_resolve.py --gold test_gold.jsonl --preds /tmp/tuned.jsonl --pasal-repo <PASAL_REPO> --catalog-jsonl <SLIM_CATALOG> --out /tmp/tavily.json
```

## What It Builds On

- White Circle Halo 1.3.1: https://github.com/whitecircle/halo
- Base model: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Open-weight consensus teacher models (`<=2024` training data only, 0% Nemotron): `mistralai/Mistral-Small-3.2-24B-Instruct-2506`, `google/gemma-4-26b-a4b-it`, `openai/gpt-oss-20b`
- Partner inference & search: Nebius Token Factory (`nvidia/Nemotron-3.5-Super-VL`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`, `zai-org/GLM-5.4`) and Tavily Search API

## Acknowledgment

- Rules read and accepted by: @ilhamfp, 2026-12-14
