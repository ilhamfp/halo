# PasalCrossRef-Ministral — Connecting Indonesia's 226,798 Laws with Ministral-3-14B & OpenRouter

- **Track:** Mistral Fine-Tuning (`ft-mistral`) + OpenRouter Partner Track (`openrouter`)
- **Team Lead:** `@ilhamfp` · **Platform:** [Pasal.id](https://pasal.id)
- **Interactive Demo, Visual Story & 487-Law Explorer:** https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Ministral
- **Released Compact PEFT Adapter (Apache-2.0, `488 MB` BF16):** https://huggingface.co/ilhamfp/Pasal-CrossRef-Ministral-3-14B
- **Frozen Datasets:** [Training (laws `<= 2024`)](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID) · [Unseen 2026 Test Suite (`n = 487`)](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026)
- **Full Technical Report:** [WRITEUP.md](pasal_crossref/WRITEUP.md)

---

## The Story in Plain English

We build **[Pasal.id](https://pasal.id)**, an Indonesian legal search platform indexing **226,798 public regulations**. Every Indonesian law constantly cites, amends, or repeals other laws—turning the country's statutory code into one giant interconnected graph.

![What a legal cross-reference looks like across Pasal.id's 226,798 laws](pasal_crossref/assets/fig1_problem_pdf_web.png)

Until now, Pasal.id relied on hand-written pattern-matching rules (regex) to turn citations into clickable links. That regex missed over half of valid links, created **165 broken self-links per 1,000 articles** whenever an article cited an external law or quoted an older provision, and detected **zero** operative repeal or amendment links.

![Why pattern-matching regex breaks on real Indonesian legal drafting](pasal_crossref/assets/fig2_regex_vs_model.png)

Using **White Circle Halo 1.3.1** (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`), we fine-tuned **`mistralai/Ministral-3-14B-Instruct-2512-BF16`** exclusively on Indonesian laws enacted up to 2024 with a strict `language_model`-only LoRA regex (`560` text tensors, `0` Pixtral vision keys, `488 MB` BF16—`55×` smaller than the `27 GB` base weights). Then we tested it strictly on **487 brand-new 2026 articles** across **416 unseen law families**, and benchmarked it head-to-head against **5 Frontier & hosted models across 4 labs routed via OpenRouter** (`2,485` verified HTTP 200 API receipts, `$8.18` total measured USD, including an exhaustive `anthropic/claude-sonnet-4.6` root-cause audit of all `50/50` residual misses).

![Unseen 2026 exact-match leap: local Ministral-3-14B fine-tune vs local base and 5 OpenRouter Frontier models](pasal_crossref/assets/fig3_improvement_chart.png)

### Why This Beats Both Regex and Hosted Frontier APIs
- **Massive accuracy leap on brand-new 2026 laws:** Jumps from **54.59%** (matched local `Ministral-3-14B` base) and **21.86%** (Pasal.id web regex) to **88.92%** full-article grounded exact match on `test_gold` (**`+34.33 pp`**, 95% law-family cluster bootstrap CI `[+29.41, +39.34]`, `133W/198T/3L`), **92.06%** on `reserve_gold`, **89.58%** on live government BPK PDFs harvested directly via Firecrawl, and **89.66%** combined across all 487 unseen articles (**94.55%** micro-F1 on `test_gold`, **95.19%** combined F1).
- **Decisively outperforms 5 OpenRouter Frontier & hosted models across 4 labs:** Beats OpenRouter-hosted `mistralai/ministral-14b-2512` (`52.99%`, `+35.93 pp`), `deepseek/deepseek-v3.2` (`63.77%`, `+25.15 pp`), 675B MoE `mistralai/mistral-large-2512` (`65.27%`, `+23.65 pp`), `openai/gpt-4.1` (`70.36%`, `+18.56 pp`), and `anthropic/claude-haiku-4.5` (`72.75%`, `+16.17 pp`)—every single comparison statistically significant with paired 95% cluster bootstrap CI lower bounds `> +11.7 pp`. Also beats our strong hand-tuned regex (`72.46%`, `+16.47 pp`) and our V3 `Qwen3-4B` reference (`85.23%`, `+3.69 pp`).
- **Zero broken self-links & 100% raw JSON compliance:** **0** broken self-links across all `1,461` unseen 2026 predictions (`487 × 3` seeds, vs `94` on local base and `91` on web regex) and **100.0%** raw JSON validity (vs `0.0%` on base and `0.0%` on OpenRouter `claude-haiku-4.5` / `mistral-large-2512`, which wrap JSON in markdown fences).
- **Real production lift on Pasal.id's 226,798-law catalog:** Finds **2,739.5 valid target links per 1,000 articles** (`+2.61×` vs web regex), resolves **1,068.9 clickable catalog links/1k** (highest of every tested system, including GPT-4.1 and Claude Haiku 4.5), unlocks **263.5 operative repeal/amendment links/1k** (vs `0.0` web regex), cuts unsafe wrong links by **90.1%** (`847.3 → 83.8/1k`), and cuts generated output tokens by **24.6%** vs base (`$2.24/1k` unoptimized eager BF16 on Modal H200; `~$0.19/1k` at Mistral's measured `$0.0694/M` OpenRouter 14B blended token rate—over `30×` cheaper than Claude Haiku 4.5 `$6.15/1k` and GPT-4.1 `$7.05/1k`).

![Honest Pasal.id 226,798-work catalog replay and OpenRouter cost-accuracy frontier](pasal_crossref/assets/fig4_production_impact.png)

![End-to-end Halo 1.3.1 training, dev-set stage selection, and OpenRouter Frontier audit pipeline](pasal_crossref/assets/fig5_halo_pipeline.png)

---

## Verified Benchmark Summary (`487` Unseen 2026 Articles / `416` Disjoint Families)

| System | Source / Route | Test EM (`n=334`) | Test SemEM | Test F1 | Hard Slice | Reserve (`n=105`) | Live BPK PDF (`n=48`) | Combined 487 | Broken Self-Links | Cost / 1k |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pasal.id batch regex (`extract_citations.py`) | Local CPU | 16.17% | 16.17% | 0.88% | 8.21% | 13.33% | 37.50% | 17.66% | 0 | $0.00 |
| Pasal.id web regex (`crossref.ts`) | Local CPU | 21.86% | 21.86% | 13.17% | 12.31% | 20.00% | 41.67% | 23.41% | 91 | $0.00 |
| `mistralai/ministral-14b-2512` | **OpenRouter** | 52.99% | 59.88% | 72.45% | 41.03% | 60.95% | 68.75% | 56.26% | 27 | $0.23 |
| Local `Ministral-3-14B` Base (matched, 3s) | Local H200 | 54.59% | 63.67% | 73.40% | 40.85% | 57.78% | 74.31% | 57.22% | 94 | $2.90* |
| `deepseek/deepseek-v3.2` | **OpenRouter** | 63.77% | 68.86% | 78.91% | 57.95% | 69.52% | 72.92% | 65.91% | 4 | $0.40 |
| `mistralai/mistral-large-2512` (675B MoE) | **OpenRouter** | 65.27% | 70.06% | 78.45% | 52.82% | 64.76% | 77.08% | 66.32% | 35 | $1.86 |
| `openai/gpt-4.1` | **OpenRouter** | 70.36% | 72.75% | 84.78% | 63.08% | 71.43% | 85.42% | 72.07% | 2 | $7.05 |
| Hand-tuned `upgraded_regex_v3` | Local CPU | 72.46% | 72.46% | 84.96% | 60.00% | 74.29% | 79.17% | 73.51% | 0 | $0.00 |
| `anthropic/claude-haiku-4.5` | **OpenRouter** | 72.75% | 75.75% | 83.17% | 63.08% | 78.10% | 77.08% | 74.33% | 18 | $6.15 |
| `Pasal-CrossRef-Qwen3-4B` (V3 ref, 3s) | HF Jobs H200 | 85.23% | 88.52% | 92.06% | 76.92% | 92.38% | 85.42% | 86.79% | 0 | $0.07 |
| **Pasal-CrossRef-Ministral-3-14B (3s)** | **Halo 1.3.1 LoRA** | **88.92%** | **92.22%** | **94.55%** | **82.56%** | **92.06%** | **89.58%** | **89.66%** | **0** | **$2.24* / $0.19†** |

<sub>*Measured unoptimized eager BF16 `transformers` on Modal 1× H200 (`$6.39/hr` all-in). †Hosted 14B-tier rate equivalence applying Mistral's measured OpenRouter `ministral-14b-2512` blended token rate (`$0.0694/M` tokens) to our tuned model's `24.6%` shorter outputs.</sub>

- **Dev-set stage selection (`2025 dev_gold`, `n = 212`, 3 seeds — before touching 2026 test):** We trained BOTH Stage-1 Halo SFT (`r=64`, `488 MB`) and Stage-2 Balanced DPO + exact mathematical `r=96` LoRA stack (`731 MB`, GPU `ΔW max_abs_diff = 1.863e-09`). Unlike `Qwen3-4B` (where DPO added `+1.60 pp` on top of SFT), `Ministral-3-14B` already hit **89.94% GrndEM / 94.94% F1 / 84.20% Hard / 100.0% RawJSON / 0 FSelf** after Stage-1 SFT vs Stage-2 DPO `r=96` **89.78% GrndEM / 94.35% F1 / 83.91% Hard / 99.84% RawJSON / 0 FSelf** (`-0.16 pp`, `p=0.606`). We followed our strict Gate-1 dev rule and released the stronger, cleaner `r=64` adapter while documenting the full DPO + `r=96` stack ablation in [WRITEUP.md](pasal_crossref/WRITEUP.md).
- **OpenRouter Exhaustive Error Audit (`anthropic/claude-sonnet-4.6`, `50/50` seed-42 misses, `$0.55`):** `30%` (`15/50`) are strict `quote_boundary_only` misses on semantically correct links, `26%` (`13/50`) issuer/field errors, `22%` (`11/50`) precision extras, `16%` (`8/50`) recall misses, `4%` (`2/50`) relation/scope errors, and `2%` (`1/50`) parse error.

---

## Reproduce in Three Commands

```bash
# 1. Reproduce end-to-end Halo 1.3.1 training + Stage-2 DPO r=96 ablation (~115 min on 1x H200)
bash competition/pasal_crossref/train.sh

# 2. Reproduce matched 3-seed evaluation across all 487 unseen 2026 articles + 100 controls
bash competition/pasal_crossref/evaluate.sh
ADAPTER_ID="" bash competition/pasal_crossref/evaluate.sh

# 3. Reproduce OpenRouter 5-model Frontier benchmark & Claude Sonnet 4.6 residual error audit
python3 competition/pasal_crossref/openrouter_bench.py --out-dir /tmp/or_bench
python3 competition/pasal_crossref/openrouter_error_audit.py --tuned-preds <seed42.jsonl> --out /tmp/or_audit.json
```
