# PasalCrossRef-Nemotron — Connecting Indonesia's 228,681 Laws with a 30B Hybrid Mamba-MoE Model + Nebius & Tavily

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Best-use tracks: `nebius`
- Team lead: `@ilhamfp`
- Branch of the public fork that holds the final code: `pasal-nemotron-crossref`
- Platform: [Pasal.id](https://pasal.id)
- Released Adapter (53.2 MB exact stacked PEFT, Apache-2.0): https://huggingface.co/ilhamfp/Pasal-CrossRef-Nemotron-3.5-Lightning
- Interactive Demo & Visual Story (no sign-in required): https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Nemotron
- Datasets: [Training (laws up to 2024)](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID) · [Unseen 2026 Test Suite](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026)
- Full Technical Report: [WRITEUP.md](pasal_crossref/WRITEUP.md)

---

## The Story in Plain English

We run **[Pasal.id](https://pasal.id)**, an Indonesian legal platform indexing **228,681 public regulations**. Every Indonesian statute constantly cites, amends, or repeals other statutes—forming a dense dependency graph that lawyers, regulators, and citizens rely on to know which provisions are still in force.

![Why linking Indonesia's 228,681 laws breaks pattern-matching rules](pasal_crossref/assets/fig1_problem_pdf_web.png)

Pasal.id's legacy regex linker (`crossref.ts`) missed over half of valid citations, emitted **164.7 broken self-links per 1,000 articles** whenever an amending clause quoted an external article, and detected **zero** amendment or repeal actions.

Using **White Circle Halo 1.3.1** (`hopper-1.3.1`) on a single H200 GPU (`ep=1`, `use_grouped_gemm: true`), we post-trained **`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`** exclusively on laws enacted up to 2024 (**0% Nemotron models in our training data**) into a compact **53.2 MB** stock-PEFT adapter—1,180× smaller than the 63 GB base weights—then tested it strictly on **487 brand-new 2026 articles** across 416 unseen law families.

![Gate 1 dev selection and Nemotron Halo 1.3.1 engineering](pasal_crossref/assets/fig2_nemotron_architecture_lora.png)

### Three Nemotron-3.5-Lightning Engineering Findings
1. **Exact 53.2 MB Portable Stacked PEFT (`r=64`, avoids `peft#4254`):** Targeting `[q_proj, k_proj, v_proj, o_proj, in_proj]` (skipping `conv1d` and Mamba `out_proj`) mathematically stacks Stage-1 SFT (`r=32`) and Stage-2 Balanced DPO (`r=32`) into one **53.2 MB** `r=64` adapter that reloads cleanly in stock `PeftModel.from_pretrained` in **12.7s** (`0.05 GB` vs `59 GB` full-expert merge).
2. **Native Router Bias Discovery (`+3.78 pp` on `dev_gold`):** When routed MoE experts stay frozen under portable LoRA, preserving the base model's pretrained `e_score_correction_bias` at inference outperformed overriding Halo's `router_balancing_biases.pt` sidecar (**82.55%** vs **78.77%** on 2025 `dev_gold`), making pure stock `PeftModel` both simpler and more accurate.
3. **3.0× Decode Speedup via Pure PyTorch `torch._grouped_mm`:** Replacing `transformers`' Python per-expert loop across all 23 `NemotronHExperts` layers in place (0 extra VRAM, zero Halo runtime dependency) cuts `bs=48` decode from **19.49s → 6.55s** inside `hopper-1.3.1`.

![Unseen 2026 benchmark accuracy comparison](pasal_crossref/assets/fig3_2026_benchmark_comparison.png)

### Headline Impact on Unseen 2026 Indonesian Legislation + Nebius & Tavily
- **+52.69 pp over untouched base (0 regressions):** Jumps from **27.94%** (base Nemotron-3.5-Lightning) and **21.86%** (Pasal.id production web regex) to **80.64%** full-article grounded exact match on `test_gold` (`n=334`, 95% law-family cluster CI `[+47.60, +57.62]`, `197W/137T/0L`), **82.22%** on `reserve_gold` (`n=105`), **83.33%** on live Firecrawl BPK PDFs (`n=48`, **0** false self-links), and **81.25%** across all **487** unseen 2026 articles.
- **Beats its 4× larger 120B flagship sibling by +13.57 pp:** Outperforms `nvidia/Nemotron-3.5-Super-VL` (120B-A12B on Nebius Token Factory, **67.07%** test EM; `[+8.41, +18.88]`, `p=0.00000`) and hand-tuned `upgraded_regex_v3` (**72.46%**, `+8.18 pp`, `p=0.00020`). On everyday representative Indonesian articles (`RepEM`), our 3B-active specialist reaches **95.44%** on `test_gold` and **95.59%** across all 487 articles—surpassing even 100%-cloud `DeepSeek-V4.1-Flash` (**91.53%**) and `GLM-5.4` (**94.71%**).
- **Zero catastrophic forgetting (100 general controls × 3 seeds):** Overall general-control strict accuracy rises from **91.00% → 92.33%** (`+1.33 pp`), with **0 regressions** across all 5 suites (`fresh/tools` 100%, `general/tools` 100%, `general/knowledge` 100%, `general/math` 85.0%, `general/instructions` 76.7%).
- **Best Use of Nebius (Token Factory + Tavily):**
  - **Nebius Token Factory selective escalation:** Across **2,097 HTTP 200 requests** (0 errors, ~$3.58 total across `Nemotron-3.5-Super-VL`, `DeepSeek-V4.1-Flash-1017`, and `GLM-5.4`), our dev-calibrated policy escalates only **17.1%** of hard amending/gate-failed `test_gold` articles while retaining **82.9%** locally—lifting `test_gold` EM from **80.84% → 87.13%** (`+6.29 pp`, 25W/4L, beating 100%-cloud DeepSeek-V4.1-Flash 84.73%) with DeepSeek-V4.1-Flash and **80.84% → 88.32%** (`+7.49 pp`, 27W/2L) with GLM-5.4, with **98.0%–100.0%** precision on cross-model agreement.
  - **Tavily live `*.go.id` last-mile citation recovery:** On Pasal.id's live **228,681-work** catalog replay, our model lifts valid grounded links **7.9×** (**314.4 → 2,470.1 / 1k**), unlocks **236.5** operative amend/repeal edges/1k (vs `0`), and cuts unsafe wrong links **-78.1%** (**847.3 → 185.6 / 1k**) and broken self-links **-94.5%** (**164.7 → 9.0 / 1k**). For the remaining 43 unindexed external mentions (29 unique statutes), Tavily recovers **14/29 unique statutes (18/43 mentions, 41.9%)** live to verified official `.go.id` URLs (`peraturan.bpk.go.id`, `jdih.kemenkeu.go.id`, `ojk.go.id`, `jdih.sukoharjokab.go.id`) in **8.3s** using **29 credits** with **0 false positives**.

![Honest Pasal.id production replay and Tavily official .go.id recovery](pasal_crossref/assets/fig4_pasal_production_and_tavily.png)

![End-to-end Halo 1.3.1 + Nemotron-3.5-Lightning + Nebius + Tavily pipeline](pasal_crossref/assets/fig5_halo_nebius_tavily_pipeline.png)

---

## Verified Benchmark Summary (487 Unseen 2026 Articles / 416 Disjoint Families)

| System | Test EM (`n=334`) | Test SemEM | Test F1 | Rep Slice | Hard Slice | Reserve (`n=105`) | Live BPK PDF (`n=48`) | Combined 487 | Broken Self-Links |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pasal.id old batch regex (`extract_citations.py`) | 16.17% | 16.17% | 0.88% | 27.34% | 8.21% | 13.33% | 37.50% | 17.66% | 0 |
| Pasal.id current web regex (`crossref.ts`) | 21.86% | 21.86% | 13.17% | 35.25% | 12.31% | 20.00% | 41.67% | 23.41% | 91 |
| Untouched `Nemotron-3.5-Lightning` 30B (3s) | 27.94% | 29.84% | 39.93% | 43.88% | 16.58% | 24.76% | 30.56% | 27.52% | 97 |
| Nebius `Nemotron-3.5-Super-VL` 120B (4× larger) | 67.07% | 69.76% | 75.59% | 77.70% | 59.49% | 65.71% | 68.75% | 66.94% | 31 |
| Hand-tuned `upgraded_regex_v3` | 72.46% | 72.46% | 84.96% | 89.93% | 60.00% | 74.29% | 79.17% | 73.51% | 0 |
| Halo 1.3.1 Stage-1 SFT Only (3s) | 79.74% | 83.13% | 85.85% | 94.48% | 69.23% | 81.90% | 83.33% | 80.56% | 72 |
| **Pasal-CrossRef-Nemotron-3.5-Lightning (Ours, 3s)** | **80.64%** | **83.83%** | **86.49%** | **95.44%** | **70.09%** | **82.22%** | **83.33%** | **81.25%** | **47** |
| Nebius `DeepSeek-V4.1-Flash` (100% cloud) | 84.73% | 85.93% | 91.33% | 89.93% | 81.03% | 88.57% | 93.75% | 86.45% | 6 |
| **Ours + Nebius DeepSeek-V4.1 Escalation (17.1% hard)** | **87.13%** | **88.62%** | **91.96%** | — | — | **88.57%** | **91.67%** | — | **3** |
| **Ours + Nebius GLM-5.4 Escalation (17.1% hard)** | **88.32%** | **90.42%** | **92.81%** | — | — | **86.67%** | **85.42%** | — | **3** |
| Nebius `zai-org/GLM-5.4` (100% frontier cloud) | 89.82% | 92.52% | 93.52% | 94.24% | 86.67% | 87.62% | 91.67% | 89.53% | 0 |

*(Note: 3-seed arms pool `487 × 3 = 1,461` predictions for Broken Self-Links; single-seed cloud/regex arms cover `487` predictions; selective escalation rows use seed 42 local predictions = `334` test items.)*

## How to reproduce

```bash
# Single command from submission.yaml (run.command) — works on both base_commit and submitted commit (~31 min on 1x H200)
bash -c 'curl -fsSL https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Nemotron/resolve/4da4f106946851dceb33c20ad804ad90f65b73d2/reproduce.pyz -o /tmp/pasal_nemotron_reproduce.pyz && echo "49b6f25a6c9620342a071428ff5f44fbac224eca0471fcebc8ced441d518167a  /tmp/pasal_nemotron_reproduce.pyz" | sha256sum -c - && python3 /tmp/pasal_nemotron_reproduce.pyz'

# Or reproduce full Halo 1.3.1 training + 3-seed evaluation directly from this branch (1x H200, hopper-1.3.1)
bash competition/pasal_crossref/train.sh
bash competition/pasal_crossref/evaluate.sh
MODEL_ID=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 bash competition/pasal_crossref/evaluate.sh
```

- Hardware: `1× H200` (141 GB), Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (~31 min per 3-seed tuned evaluation; ~81 min full SFT + Balanced DPO training).

## What it builds on

- White Circle Halo 1.3.1: https://github.com/whitecircle/halo
- Base model: https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Open-weight consensus teacher models (`<=2024` training data only, 0% Nemotron): `mistralai/Mistral-Small-3.2-24B-Instruct-2506`, `google/gemma-4-26b-a4b-it`, `openai/gpt-oss-20b`.

## Acknowledgment

- Rules read and accepted by: @ilhamfp, 2026-12-14
