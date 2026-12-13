# PasalCrossRef — Connecting Indonesia's 226,798 Laws with a Small Open AI Model

- **Track:** Hugging Face Post-Training (`ft-hf`) + Best Use of Firecrawl (`firecrawl`)
- **Team Lead:** `@ilhamfp` · **Platform:** [Pasal.id](https://pasal.id)
- **Interactive Demo & Visual Story:** https://huggingface.co/spaces/ilhamfp/PasalCrossRef
- **Released Model (Apache-2.0):** https://huggingface.co/ilhamfp/Pasal-CrossRef-Qwen3-4B
- **Datasets:** [Training (laws up to 2024)](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID) · [Unseen 2026 Test Suite](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026)
- **Full Technical Report:** [WRITEUP.md](pasal_crossref/WRITEUP.md)

---

## The Story in Plain English

We run **[Pasal.id](https://pasal.id)**, an Indonesian legal platform indexing **226,798 public regulations**. Every Indonesian law constantly cites, amends, or repeals other laws—turning the country's legal code into one giant interconnected web.

![What a legal cross-reference looks like across Pasal.id's 226,798 laws](pasal_crossref/assets/fig1_problem_pdf_web.png)

Previously, we relied on pattern-matching rules (regex) to turn those citations into clickable links. Regex missed more than half of valid citations, created **165 broken self-links per 1,000 articles** whenever a clause referenced an external constitution or quoted an older article, and found **zero** repeal or amendment links.

Using **White Circle Halo**, **Hugging Face Jobs** (1 GPU for 55 minutes), and **Firecrawl** (for live 2026 government PDFs), we post-trained a small open 4B model (`Qwen3-4B-Instruct-2507`) exclusively on laws enacted up to 2024—then tested it strictly on **487 brand-new 2026 articles** across 416 unseen law families.

![Accuracy jump on unseen 2026 Indonesian regulations](pasal_crossref/assets/fig3_improvement_chart.png)

### Why It Actually Works for Pasal.id
- **Big leap in accuracy:** Jumps from **28.8%** (untouched 4B) and **21.9%** (our current web regex) to **85.2%** full-article exact match on unseen 2026 laws (**92.4%** on reserve laws, **85.4%** on raw BPK PDFs harvested directly via Firecrawl)—outperforming open models 6–8× larger (`Qwen3-32B` 52.7%, `Mistral-24B` 67.4%, `Gemma-4-26B` 72.2%) and a strong hand-tuned regex (`72.5%`).
- **Zero broken self-links:** **0** broken self-links across all `1,461` unseen 2026 runs (`487 × 3` seeds). Every link includes an exact verbatim quote checked deterministically before publishing.
- **Built for real production:** Replayed against Pasal.id's live 226,798-law catalog, it finds **2,668 valid links per 1,000 articles** (`2.5×` more than our web regex), cuts unsafe wrong links by **87.3%**, unlocks **245 repeal & amendment links per 1,000 articles** (vs `0` today), and runs offline at **18 articles/sec ($0.07 per 1,000 articles)**.

![Production impact on Pasal.id's 226,798-law catalog](pasal_crossref/assets/fig4_production_impact.png)

![How we built PasalCrossRef end to end with Halo, Hugging Face Jobs, and Firecrawl](pasal_crossref/assets/fig5_halo_pipeline.png)

---

## Verified Benchmark Summary (487 Unseen 2026 Articles / 416 Disjoint Families)

| System | Test Exact (`n=334`) | Test SemEM | Test F1 | Hard Slice | Reserve (`n=105`) | Live BPK PDF (`n=48`) | Combined 487 | Broken Self-Links |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pasal.id old batch regex (`extract_citations.py`) | 16.17% | 16.17% | 0.88% | 8.21% | 13.33% | 37.50% | 17.66% | 0 |
| Pasal.id current web regex (`crossref.ts`) | 21.86% | 21.86% | 13.17% | 12.31% | 20.00% | 41.67% | 23.41% | 91 |
| Untouched `Qwen3-4B` (4-shot, 3s) | 17.07% | 19.06% | 39.00% | 8.89% | 20.32% | 33.33% | 19.37% | 12 |
| `Qwen3-4B` Guided-JSON (3s) | 28.34% | 30.44% | 46.95% | 17.44% | 29.84% | 43.75% | 30.18% | 95 |
| Untouched `Qwen3-4B` (zero-shot, matched) | 28.84% | 30.64% | 46.43% | 16.75% | 26.98% | 45.14% | 30.05% | 87 |
| `GPT-OSS-20B` (5× larger, zs) | 45.81% | 47.90% | 37.63% | 29.74% | 48.57% | 58.33% | 47.64% | 2 |
| `Qwen3-32B` (8× larger, zs) | 52.69% | 59.28% | 68.63% | 41.03% | 56.19% | 60.42% | 54.21% | 49 |
| `Mistral-Small-3.2-24B` (6× larger, zs) | 67.37% | 74.25% | 78.73% | 56.92% | 71.43% | 77.08% | 69.20% | 61 |
| `Gemma-4-26B-A4B` (6.5× larger, zs) | 72.16% | 77.84% | 80.89% | 60.51% | 80.00% | 81.25% | 74.74% | 17 |
| Hand-tuned `upgraded_regex_v3` | 72.46% | 72.46% | 84.96% | 60.00% | 74.29% | 79.17% | 73.51% | 0 |
| Stage-1 Training Only (Halo SFT, 3s) | 83.63% | 87.82% | 90.19% | 74.70% | 92.38% | 85.42% | 85.69% | 0 |
| **Pasal-CrossRef-Qwen3-4B (SFT + Balanced DPO, 3s)** | **85.23%** | **88.52%** | **92.06%** | **76.92%** | **92.38%** | **85.42%** | **86.79%** | **0** |
| Pasal-CrossRef-Qwen3-4B (vLLM H200 greedy) | 85.33% | 88.62% | 91.88% | 77.44% | 92.38% | 85.42% | 86.86% | 0 |

- **Statistical rigor (`test_gold`, 301 law families, 5,000 bootstrap draws):** **+56.39 pp** `[+51.06, +61.49]` (`194W/140T/0L`) vs matched base; **+1.60 pp** `[+0.40, +3.04]` (`p = 0.0034`) from Stage-2 balanced DPO over Stage-1 SFT; **+32.53 pp** vs `Qwen3-32B`; **+13.07 pp** vs `Gemma-4-26B`; **+12.77 pp** vs hand-tuned regex.
- **General skills preserved (100 unrelated controls, 3 seeds):** `general/tools` **100.0%**, `fresh/tools` **100.0%** (`+10.0 pp`), `general/knowledge` **85.0%** (`+1.7 pp`), `general/instructions` **66.7%** (`+26.7 pp`), `general/math` **66.7% strict / 71.7% extracted** (vs base `0.0% / 95.0%`).

## Reproduce in Two Commands

```bash
# 1. Reproduce end-to-end Halo 1.3.0 training from pinned HF dataset (~55 min on 1x H200)
bash competition/pasal_crossref/train.sh

# 2. Reproduce 3-seed evaluation across all 487 unseen 2026 articles + 100 controls
bash competition/pasal_crossref/evaluate.sh
MODEL_ID=Qwen/Qwen3-4B-Instruct-2507 bash competition/pasal_crossref/evaluate.sh
```
