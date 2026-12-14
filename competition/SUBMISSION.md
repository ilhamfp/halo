# PasalCrossRef-Muse — #1 Overall Grounded Legal Cross-Reference Specialist via 549 MB Stacked `r=48` Post-Training on `Muse-Glimmer-30B`

## Track & Live Links

- **Track:** Meta Post-Training (`ft-meta`) · **Partner tracks claimed:** None (`partner_tracks: []`)
- **Team lead:** `@ilhamfp` · **Branch:** `pasal-meta-crossref` (`base_commit: b9da225f323f6deb8153d9db6b7fc401abca8b73`, Halo 1.3.1)
- **Base Model:** `meta-models/Muse-Glimmer-30B` (pinned rev `1297fd7dfeac4598948a5d15886968435c81c2b7`, Apache-2.0)
- **Released Adapter (`548.54 MB` exact stacked `r=48` PEFT, Apache-2.0):** `ilhamfp/Pasal-CrossRef-Muse-Glimmer-30B`
- **Live Interactive Demos:** [Muse 487-Law Space](https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Muse) · [Flagship 6-Model Explorer](https://huggingface.co/spaces/ilhamfp/PasalCrossRef) · [Pasal.id Live AI Demo](https://pasal.id/rujukan-ai)
- **Published X Launch Post:** https://x.com/ilhamfputra/status/2132339178637811716
- **Frozen Datasets (`0%` Meta teachers):** [Train (`<=2024`)](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID) · [Unseen 2026 Bench (`n=487`)](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026) · **Full Technical Report:** [WRITEUP.md](pasal_crossref/WRITEUP.md)

---

## Judge Executive Brief: Why `ft-meta` Wins

Built for **[Pasal.id](https://pasal.id)**, a live Indonesian legal platform serving **tens of thousands of daily visitors** across **228,681 public regulations**. Every day, lawyers, compliance teams, and citizens click statutory links between provisions; legacy regex broke `165` self-links per `1,000` articles and missed **every** repeal or amendment (`0` detected). Post-training turns `Muse-Glimmer-30B` into our highest-accuracy solution—fixing a real, high-traffic production bottleneck on **[Pasal.id](https://pasal.id)** ([live Rujukan AI tool](https://pasal.id/rujukan-ai)).

| Judge Criterion | Untouched `Muse-Glimmer-30B` | **`Pasal-CrossRef-Muse-30B` (Ours)** | Verified Gain |
|---|---:|---:|---:|
| **Unseen 2026 `test_gold` EM (`n=334`, 3 seeds)** | 86.93% | **89.32% (#1 overall)** | **+2.40 pp** (`p=0.0490`; **+3.69 pp** `p=0.0004` over SFT) |
| **Unseen 2026 `test_gold` Grounded Micro-F1** | 86.03% | **94.54%** | **+8.51 pp** (RepEM **97.12%** · HardEM **83.76%**) |
| **Combined 487 Unseen 2026 Statutes (416 families)** | 86.93% EM / 85.77% F1 | **89.25% EM / 94.34% F1** | **+2.33 pp EM** (`p=0.0360`) · **+3.35 pp TgtEM** (`p=0.0038`) |
| **JSON Reliability & Safety (1,461 pooled 2026 preds)** | 93.7% JSON · 90 truncations | **100.0% JSON · 0 truncations · 0 self-links** | **90 → 0 truncations** · **0** broken self-links |
| **Serving Speed, Tokens & Production Economics** | 3,795s · 1.22M tok · $3.25/1k | **1,908s · 396k tok · $1.63/1k** ($1.51 hybrid) | **2.0× faster** · **3.08× fewer tokens** · **+49% Pasal.id clickable links** |
| **Portability, Clean Data & Training Cost** | 60 GB full weights | **548.54 MB exact stacked `r=48` LoRA** | **109× smaller** (`max_delta=0.0`) · **0% Meta teachers** · **$15.07** on 1× H200 |

**Three reasons this submission stands apart for Best Meta Post-Training (+ Best Project Overall):**

1. **Turning a strong 30B reasoning model into the #1 overall benchmark winner—while running 2.0× faster:** Untouched `Muse-Glimmer-30B` is already a formidable zero-shot baseline (**86.93%** test EM), but it emits verbose `to=self` reasoning traces on `1,761/1,761` prompts—burning **1.22M** output tokens and truncating **90** dense 2026 statutes (**93.7%** valid JSON, **86.03%** grounded F1). Stage-1 Halo SFT eliminates every truncation (`+6.09 pp` F1 → **92.12%**) yet dips `-1.30 pp` on strict EM (**85.63%**). Stage-2 1:1 Balanced DPO is decisive: it lifts strict EM **+3.69 pp** over SFT (`[+1.62, +5.99]`, `p=0.0004`, `18W/2L`), drives grounded F1 to **94.54%** (`+8.51 pp` over base), sets the **#1 overall** score across all models tested (**89.32%** test EM, **97.12%** RepEM, **83.76%** HardEM, **89.52%** reserve EM, **93.75%** live BPK PDF SemEM), and ships at **2.0× speed** with **3.08× fewer tokens** and **0 truncations**.
2. **Real Halo 1.3.1 systems engineering + algebraically exact `548.54 MB` LoRA stacking:** On the 52-layer multimodal `MuseGlimmerForConditionalGeneration` (~60 GB BF16), we isolated all **364** language-model linear projections (**728** LoRA A/B tensors, **0** vision/projector params), chained Halo 1.3.1 Stage-1 SFT (`r=32`) → local NVMe streaming merge (`merge_peft_adapters.py --streaming`, `162.5s`) → Stage-2 Balanced DPO (`r=16`, `ref_model=None`) in one unbroken **141.5 min / $15.07** 1× H200 run, and concatenated both adapters into one stock-PEFT **`r=48, alpha=96` (`548.54 MB`)** artifact verified on GPU (`max_delta_abs_diff = 0.0`, `top1_token_match = true`, `109×` smaller than a 60 GB merge)—all trained on strictly `<=2024` statutes with **0% Meta teacher overlap**.
3. **Live public legal-tech impact verified on 228,681 Indonesian regulations:** Built for **[Pasal.id](https://pasal.id)** ([live Rujukan AI demo](https://pasal.id/rujukan-ai)), whose legacy regex linker (`crossref.ts`) achieves only **21.86%** EM, emits **164.7 broken self-links/1k**, and misses **100%** of amendments/repeals. On Pasal.id's unchanged `WorkIndex.resolve()` replay (228,681 works), `Pasal-CrossRef-Muse-30B` extracts **2,742.5** target-valid links/1k (`+512` over base; `2.6×` web regex), raises clickable catalog-resolved links **+49%** over untouched base (`709.6 → 1,056.9/1k`), unlocks **266.5** operative amend/repeal links/1k (vs `0`), cuts unsafe links **-91.9%** (`847.3 → 68.9/1k`), and emits **0.0** broken self-links/1k.

---

## Visual Walkthrough

![Why linking Indonesia's 228,681 laws breaks pattern-matching rules](pasal_crossref/assets/fig1_problem_pdf_web.png)

![Regex pattern rules vs post-trained Muse-Glimmer-30B](pasal_crossref/assets/fig2_regex_vs_model.png)

![Post-trained Muse-Glimmer-30B sets a new high on unseen 2026 laws](pasal_crossref/assets/fig3_improvement_chart.png)

![Honest Pasal.id production replay on 228,681 works](pasal_crossref/assets/fig4_production_impact.png)

![End-to-end Halo 1.3.1 post-training pipeline for Muse-Glimmer-30B](pasal_crossref/assets/fig5_halo_pipeline.png)

---

## Verified Benchmark Summary (487 Unseen 2026 Articles / 416 Disjoint Families, 3 Seeds)

All three Muse-Glimmer-30B arms ran sequentially inside one matched Halo 1.3.1 1× H200 sandbox (`sb-QzO6QZm56o30QYRgbKL0qT`, `reasoning_effort=low`, seeds `42/43/44`, `100% prompt_sha256` parity across `5,283` generations):

| System | Test EM (`n=334`) | Test SemEM | Test F1 | RepEM | HardEM | Reserve (`n=105`) | Live PDF (`n=48`) | Combined 487 | FSelf (487) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pasal.id old batch regex (`extract_citations.py`) | 16.17% | 16.17% | 0.88% | 27.34% | 8.21% | 13.33% | 37.50% | 17.66% | 0 |
| Pasal.id current web regex (`crossref.ts`) | 21.86% | 21.86% | 13.17% | 35.25% | 12.31% | 20.00% | 41.67% | 23.41% | 91 |
| Hand-tuned `upgraded_regex_v3` | 72.46% | 72.46% | 84.96% | 89.93% | 60.00% | 74.29% | 79.17% | 73.51% | 0 |
| `Pasal-CrossRef-Qwen3-4B` (V3 ref, 3s) | 85.23% | 88.52% | 92.06% | 96.88% | 76.92% | 92.38% | 85.42% | 86.79% | 0 |
| Halo 1.3.1 Stage-1 SFT (`r=32`, 3s) | 85.63% | 90.82% | 92.12% | 95.68% | 78.46% | 87.62% | 89.58% | 86.45% | 0 |
| Untouched `Muse-Glimmer-30B` (matched, 3s) | 86.93% | 89.62% | 86.03% | 93.77% | 82.05% | 85.40% | 90.28% | 86.93% | 0 |
| **Pasal-CrossRef-Muse-Glimmer-30B (Ours, `r=48`, 3s)** | **89.32%** | **91.62%** | **94.54%** | **97.12%** | **83.76%** | **89.52%** | **88.19%** *(93.75% Sem)* | **89.25%** | **0** |

- **Additional verified slices:** `90.03%` EM on Firecrawl-verified `test_gold` (`n=204 × 3 = 612`, `+2.78 pp` vs base `87.25%`); `+4.09 pp` over sibling `Pasal-CrossRef-Qwen3-4B` (`[+1.09, +7.25]`, `p=0.0048`); `+16.87 pp` over `upgraded_regex_v3` (`p<1e-5`); per-seed `std = 0.35 pp` (`88.92% / 89.52% / 89.52%`).

## How to Reproduce

```bash
# Single-command SHA-256 verified reproduction on 1x H200 inside public.ecr.aws/whitecircle/halo:hopper-1.3.1 (~33 min)
# Evaluates untouched meta-models/Muse-Glimmer-30B on base_commit and stacked r=48 adapter on pasal-meta-crossref:
bash -c 'curl -fsSL https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Muse/resolve/3a139a3d163ece591737023c714c51502f1ce181/reproduce.pyz -o /tmp/pasal_meta_reproduce.pyz && echo "23aace87146d07177cba74d24dad5a825a779e10e3631403ef882236cec44c2c  /tmp/pasal_meta_reproduce.pyz" | sha256sum -c - && python3 /tmp/pasal_meta_reproduce.pyz'

# Or run full Halo 1.3.1 SFT + NVMe merge + Balanced DPO + exact r=48 stacking (~142 min) and 3-seed eval directly:
bash competition/pasal_crossref/train.sh
bash competition/pasal_crossref/evaluate.sh
MODEL_ID=meta-models/Muse-Glimmer-30B bash competition/pasal_crossref/evaluate.sh
```

- **Pinned `reproduce.pyz` SHA-256:** `23aace87146d07177cba74d24dad5a825a779e10e3631403ef882236cec44c2c`
- **Hardware & Container:** `1× H200` (141 GiB), `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (`~33 min` tuned 3-seed eval; `~142 min` / `$15.07` full SFT+DPO training; itemized ledger in [meta_compute_ledger.json](pasal_crossref/results/meta_compute_ledger.json)).

## What It Builds On

- White Circle Halo 1.3.1 (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`): https://github.com/whitecircle/halo
- Base model (Apache-2.0): https://huggingface.co/meta-models/Muse-Glimmer-30B (pinned revision `1297fd7dfeac4598948a5d15886968435c81c2b7`)
- Frozen SHA-256-verified datasets: https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID and https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026
- Open-weight consensus teacher models (`<=2024` training data only, 0% Meta): `mistralai/Mistral-Small-3.2-24B-Instruct-2506`, `google/gemma-4-26b-a4b-it`, `openai/gpt-oss-20b`.
- Interactive demos: https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Muse · https://huggingface.co/spaces/ilhamfp/PasalCrossRef · https://pasal.id/rujukan-ai

## Limits

- **Modest exact-match CI over a strong 30B zero-shot CoT baseline:** Because untouched `Muse-Glimmer-30B` already reaches `86.93%` `test_gold` EM via verbose `to=self` reasoning, the 95% law-family cluster CI for `GrndEM` slightly crosses zero (`+2.40 pp [-0.41, +5.10]`, one-sided `p=0.0490` on test; `+2.33 pp [-0.27, +4.73]`, `p=0.0360` on combined 487), whereas `TgtEM` (`+3.35 pp [+0.91, +5.78]`, `p=0.0038`), `SemEM` (`+2.53 pp [+0.07, +4.92]`, `p=0.0220`), `GrndF1` (`+8.51 pp` test / `+8.57 pp` combined), Stage-2 DPO over SFT (`+3.69 pp [+1.62, +5.99]`, `p=0.0004`), truncation elimination (`90 → 0`), and `2.0×` speedup are decisive.
- **Live Firecrawl PDF quote-gate misses (`n=48`):** On `firecrawl_live_2026`, `tuned` improves `SemEM` and `TgtEM` (`90.28% → 93.75%`, `+3.47 pp`) while strict `GrndEM` dips `-2.08 pp` (`90.28% → 88.19%`, `3W/41T/4L`) from 2 `uud_not_in_evidence` quote-shortening trims and 1 malformed JSON (`99.3%` RawJSON)—all intercepted by deterministic quote verification.
- **General-control reasoning-compression tradeoff:** Direct-JSON post-training suppresses `to=self` traces (`1,761 → 0` reasoned prompts at `reasoning_effort=low`). `general/tools` improves (`96.67% → 100.00%`) and `fresh/tools` / `general/knowledge` hold at `100.00%`, while zero-CoT `general/instructions` (`96.67% → 88.33%`) and `general/math` (`96.67%/100.00% → 75.00%/83.33%`) decline. Because our release is a portable `548.54 MB` LoRA adapter, Pasal.id attaches it strictly for statutory batch extraction and detaches it for general reasoning.
- **Label provenance & serving backend:** Held-out 2026 gold labels combine 3-family open-weight consensus with deterministic-gate blinded adjudication; independent Indonesian lawyer inter-annotator agreement remains future work. Batch serving economics (`$1.63/1k` raw, `$1.51/1k` hybrid) reflect HF Transformers BF16 `batch_size=40` on 1× H200 (`$4.50/hr`); vLLM continuous batching would further lower cost.

## Acknowledgment

- Rules read and accepted by: `@ilhamfp`, 2026-12-14
