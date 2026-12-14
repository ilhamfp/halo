# PasalCrossRef-Gemma — Connecting Indonesia's 226,798 Laws with Gemma-4-E4B on Modal

- **Track:** Gemma Post-Training (`ft-gemma`) + Best Use of Modal (`modal`)
- **Branch:** `pasal-gemma-crossref` (`base_commit: b9da225f323f6deb8153d9db6b7fc401abca8b73`, Halo 1.3.1)
- **Team Lead:** `@ilhamfp` · **Platform:** [Pasal.id](https://pasal.id)
- **Interactive Demo & Visual Story:** https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Gemma
- **Released Stacked `r=96` LoRA Adapter (399.3 MiB BF16):** https://huggingface.co/ilhamfp/Pasal-CrossRef-Gemma-4-E4B
- **Datasets:** [Training (laws up to 2024)](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID) · [Unseen 2026 Test Suite](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026)
- **Full Technical Report:** [WRITEUP.md](pasal_crossref/WRITEUP.md)

---

## The Story in Plain English

We run **[Pasal.id](https://pasal.id)**, an Indonesian legal platform indexing **226,798 public regulations**. Every Indonesian statute cites, amends, or repeals other laws—turning the national and regional legal code into one interconnected web.

![What a legal cross-reference looks like across Pasal.id's 226,798 laws](pasal_crossref/assets/fig1_problem_pdf_web.png)

Our legacy pattern-matching rules (regex) missed over half of valid citations, emitted **165 broken self-links per 1,000 articles** whenever a clause referenced an external constitution or quoted an older article, and found **zero** repeal or amendment links.

Running **White Circle Halo 1.3.1** end-to-end on a single **Modal 1× H200 GPU** (one 67-minute job costing **$7.13** all-in), we fine-tuned **`google/gemma-4-E4B-it`** solely on Indonesian laws up to 2024 and merged two training stages (SFT + Balanced DPO) into one compact **399 MB LoRA adapter** (`40×` smaller than full 16 GB weights, with zero numerical loss).

![Accuracy jump on unseen 2026 Indonesian regulations](pasal_crossref/assets/fig3_improvement_chart.png)

### Why It Actually Works for Pasal.id
- **Huge leap on brand-new 2026 laws (`487` articles / `416` families):** Jumps from **31.84%** (untouched `Gemma-4-E4B`) and **21.86%** (Pasal.id web regex) to **86.23%** full-article exact match on `test_gold` (**+54.4 pts**; **90.30% F1**; **87.50%** on live Firecrawl 2026 BPK PDFs)—beating 6.5× larger `Gemma-4-26B` (**+14.1 pts**), 8× larger `Qwen3-32B` (**+33.5 pts**), hand-tuned regex (**+13.8 pts**), and sibling `Qwen3-4B` (**+1.0 pt** on test, **+2.1 pts** on live PDFs).
- **Zero general-skill forgetting (100 unrelated control tests):** `general/tools` **100.0%**, `fresh/tools` **95.0%**, `instructions` **90.0%** (`+3.3 pts`), `knowledge` **91.7%** (`+5.0 pts`), and `math` **70.0%** (`0.0` drop vs untouched base).
- **Fast & cheap on Modal serverless vLLM:** Replayed against Pasal.id's **226,798-law** catalog, it extracts **2,596 valid links/1k** (`2.5×` web regex), unlocks **258 repeal & amendment links/1k** (vs `0` today), cuts unsafe wrong links by **84.5%** and broken self-links by **90.9%**, and serves at **19.3 articles/sec** for just **$0.07/1k** GPU cost (`$0.09/1k` all-in Modal).
- **Try our live Modal-backed Pasal.id tool right now:** [pasal.id/rujukan-ai](https://pasal.id/rujukan-ai) ([English](https://pasal.id/en/rujukan-ai)) — free Pasal.id login to test any `.go.id` URL or PDF (currently powered in production by our live 4B model on serverless Modal vLLM).

<sub>*Technical details (`+54.39 pp` 95% law-family CI `[+49.04, +59.64]`; Stage-2 DPO `+1.40 pp` `[+0.10, +2.95]`, `p=0.0208`; stacked `r=96` PEFT `max_delta = 9.31e-10`; Halo `#411` audio/text attention split) are documented in full in [WRITEUP.md](pasal_crossref/WRITEUP.md).*</sub>

![Production impact on Pasal.id's 226,798-law catalog](pasal_crossref/assets/fig4_production_impact.png)

![How we built PasalCrossRef-Gemma end to end with Halo 1.3.1 on Modal H200](pasal_crossref/assets/fig5_halo_pipeline.png)

---

## Verified Benchmark Summary (487 Unseen 2026 Articles / 416 Disjoint Families)

| System | Test Exact (`n=334`) | Test SemEM | Test F1 | Hard Slice | Reserve (`n=105`) | Live BPK PDF (`n=48`) | Combined 487 | False Self / 487 (mean) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pasal.id old batch regex (`extract_citations.py`) | 16.17% | 16.17% | 0.88% | 8.21% | 13.33% | 37.50% | 17.66% | 0.0 |
| Pasal.id current web regex (`crossref.ts`) | 21.86% | 21.86% | 13.17% | 12.31% | 20.00% | 41.67% | 23.41% | 91.0 |
| Untouched `Gemma-4-E4B-it` (matched, 3s) | 31.84% | 35.03% | 53.43% | 23.93% | 34.92% | 54.17% | 34.70% | 5.7 *(17/3s)* |
| `GPT-OSS-20B` (zero-shot) | 45.81% | 47.90% | 37.63% | 29.74% | 48.57% | 58.33% | 47.64% | 2.0 |
| `Qwen3-32B` (8× larger, zs) | 52.69% | 59.28% | 68.63% | 41.03% | 56.19% | 60.42% | 54.21% | 49.0 |
| `Mistral-Small-3.2-24B` (6× larger, zs) | 67.37% | 74.25% | 78.73% | 56.92% | 71.43% | 77.08% | 69.20% | 61.0 |
| `Gemma-4-26B-A4B` (6.5× larger same family, zs) | 72.16% | 77.84% | 80.89% | 60.51% | 80.00% | 81.25% | 74.74% | 17.0 |
| Hand-tuned `upgraded_regex_v3` | 72.46% | 72.46% | 84.96% | 60.00% | 74.29% | 79.17% | 73.51% | 0.0 |
| Halo 1.3.1 Stage-1 SFT (`r=64`, 3s) | 84.83% | 87.53% | 89.57% | 76.58% | 85.40% | 86.81% | 85.15% | 26.0 *(78/3s)* |
| `Pasal-CrossRef-Qwen3-4B` (`ft-hf` sibling, 3s) | 85.23% | 88.52% | 92.06% | 76.92% | 92.38% | 85.42% | 86.79% | 0.0 |
| **Pasal-CrossRef-Gemma-4-E4B (Stacked `r=96`, 3s)** | **86.23%** | **88.52%** | **90.30%** | **78.46%** | **84.76%** | **87.50%** | **86.04%** | **28.0 *(84/3s)*** |
| Pasal-CrossRef-Gemma-4-E4B (Modal vLLM LoRA / Merged) | 85.93% | 88.32% | 89.94% | 77.95% | 85.71% | 87.50% | 86.04% | 23.0 / 24.0 |

## How to reproduce

```bash
# Single-command SHA-256 verified reproduction on 1x H200 inside public.ecr.aws/whitecircle/halo:hopper-1.3.1 (~42 min)
bash -c 'curl -fsSL https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Gemma/resolve/add48544203178af80517ad49d9b88db36119f3e/reproduce.pyz -o /tmp/pasal_gemma_reproduce.pyz && echo "063d74bdec9ced1508a9c864cfa6965610ed5aa89a557179b046e2cede7d943b  /tmp/pasal_gemma_reproduce.pyz" | sha256sum -c - && python3 /tmp/pasal_gemma_reproduce.pyz'

# Or run training (~67 min) & 3-seed evaluation directly from this branch (pasal-gemma-crossref):
bash competition/pasal_crossref/train.sh
bash competition/pasal_crossref/evaluate.sh
MODEL_ID=google/gemma-4-E4B-it bash competition/pasal_crossref/evaluate.sh
```

## What it builds on

- White Circle Halo 1.3.1 (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`, `halo:vllm-0.32.0-1.3.1`): [https://github.com/whitecircle/halo](https://github.com/whitecircle/halo)
- Base model (Gemma Terms of Use): [https://huggingface.co/google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it)
- Frozen datasets: [https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID), [https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026)
- Modal serverless 1× H200 compute & vLLM serving: [https://modal.com](https://modal.com)

## Limits

- **False self-links vs. untouched base:** While broken self-links drop 90.9% compared to Pasal.id's legacy web regex (`164.7 → 15.0/1k` on `test_gold` replay), fine-tuning increased `Gemma-4-E4B`'s false self-link count relative to untouched base (`5.7 → 28.0` per 487 articles, `84` across 3 seeds), concentrated in nested quoted amendment blocks (`hard:pasal_perubahan_quoted_ref` `28.3%` EM). Deterministic quote verification and self-link filtering remain mandatory before auto-publishing.
- **Gold label provenance & teacher pool:** `84.2%` of 2026 gold labels derive from 3-teacher open-weight consensus/blinded pick (including same-family `Gemma-4-26B-A4B`); `blinded_adj:custom` (`n=61`, where all 3 teachers scored 0% EM) provides non-circular validation (`+40+ pp` gain), and independent Indonesian lawyer inter-annotator agreement has not yet been completed.
- **License inheritance:** Released adapter inherits the `google/gemma-4-E4B-it` Gemma Terms of Use.

## Acknowledgment

- Rules read and accepted by: `@ilhamfp`, 2026-12-14
