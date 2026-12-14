# PasalCrossRef-Ministral — Connecting Indonesia's 226,798 Laws with Ministral-3-14B & OpenRouter

- **Track:** Mistral Fine-Tuning (`ft-mistral`) + OpenRouter Partner Track (`openrouter`)
- **Branch:** `pasal-mistral-crossref` (`base_commit: b9da225f323f6deb8153d9db6b7fc401abca8b73`, Halo 1.3.1)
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

Using **White Circle Halo 1.3.1**, we fine-tuned **`mistralai/Ministral-3-14B-Instruct-2512-BF16`** solely on Indonesian laws up to 2024 into a compact **488 MB** text-only LoRA adapter (`55×` smaller than the `27 GB` base weights). We then evaluated it strictly on **487 brand-new 2026 articles** across **416 unseen law families** and benchmarked it head-to-head against **5 Frontier & hosted models across 4 labs via OpenRouter** (`2,485` verified HTTP 200 API receipts, `$8.18` total measured spend).

![Unseen 2026 exact-match leap: local Ministral-3-14B fine-tune vs local base and 5 OpenRouter Frontier models](pasal_crossref/assets/fig3_improvement_chart.png)

### Why This Beats Both Regex and Hosted Frontier APIs
- **Massive accuracy leap on brand-new 2026 laws:** Jumps from **54.59%** (untouched `Ministral-3-14B`) and **21.86%** (Pasal.id web regex) to **88.92%** full-article exact match on `test_gold` (**+34.33 pts**, **94.55% F1**), **92.06%** on `reserve_gold`, **89.58%** on live government BPK PDFs harvested via Firecrawl, and **89.66%** across all 487 unseen articles (**95.19%** combined F1).
- **Decisively outperforms 5 hosted Frontier APIs via OpenRouter:** Beats `Claude Haiku 4.5` (`72.75%`, **+16.2 pts**), `OpenAI GPT-4.1` (`70.36%`, **+18.6 pts**), `Mistral-Large-3 675B` (`65.27%`, **+23.7 pts**), `DeepSeek-V3.2` (`63.77%`, **+25.2 pts**), and hosted `Ministral-14B` (`52.99%`, **+35.9 pts**)—plus beats hand-tuned regex (`72.46%`) and our V3 `Qwen3-4B` reference (`85.23%`).
- **Zero broken self-links & 100% clean JSON:** **0** broken self-links across all `1,461` unseen 2026 test runs (down from `94` on base and `91` on web regex) and **100.0%** valid raw JSON output.
- **Ready for Pasal.id's 226,798-law catalog:** Finds **2,740 valid links per 1,000 articles** (`2.6×` web regex), resolves **1,069 clickable catalog targets/1k** (highest of any tested model, including GPT-4.1 and Claude Haiku 4.5), unlocks **264 repeal/amendment links/1k** (vs `0` today), cuts unsafe wrong links by **90.1%**, and trims output tokens by **24.6%** (`~$0.19/1k` at 14B hosted-tier rates—over **30× cheaper** than Claude Haiku 4.5 `$6.15/1k` and GPT-4.1 `$7.05/1k`).
- **Try our live Pasal.id tool right now:** [pasal.id/rujukan-ai](https://pasal.id/rujukan-ai) ([English](https://pasal.id/en/rujukan-ai)) — free Pasal.id login to test any `.go.id` URL or PDF (currently powered in production by our live 4B model on serverless Modal vLLM).

![Honest Pasal.id 226,798-work catalog replay and OpenRouter cost-accuracy frontier](pasal_crossref/assets/fig4_production_impact.png)

![End-to-end Halo 1.3.1 training, dev-set stage selection, and OpenRouter Frontier audit pipeline](pasal_crossref/assets/fig5_halo_pipeline.png)

---

## Verified Benchmark Summary (`487` Unseen 2026 Articles / `416` Disjoint Families)

| System | Source / Route | Test EM (`n=334`) | Test SemEM | Test F1 | Hard Slice | Reserve (`n=105`) | Live BPK PDF (`n=48`) | Combined 487 | False Self / 487 (mean) | Cost / 1k |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pasal.id batch regex (`extract_citations.py`) | Local CPU | 16.17% | 16.17% | 0.88% | 8.21% | 13.33% | 37.50% | 17.66% | 0.0 | $0.00 |
| Pasal.id web regex (`crossref.ts`) | Local CPU | 21.86% | 21.86% | 13.17% | 12.31% | 20.00% | 41.67% | 23.41% | 91.0 | $0.00 |
| `mistralai/ministral-14b-2512` | **OpenRouter** | 52.99% | 59.88% | 72.45% | 41.03% | 60.95% | 68.75% | 56.26% | 27.0 | $0.23 |
| Local `Ministral-3-14B` Base (matched, 3s) | Local H200 | 54.59% | 63.67% | 73.40% | 40.85% | 57.78% | 74.31% | 57.22% | 31.3 *(94/3s)* | $2.90* |
| `deepseek/deepseek-v3.2` (685B MoE) | **OpenRouter** | 63.77% | 68.86% | 78.91% | 57.95% | 69.52% | 72.92% | 65.91% | 4.0 | $0.40 |
| `mistralai/mistral-large-2512` (675B MoE) | **OpenRouter** | 65.27% | 70.06% | 78.45% | 52.82% | 64.76% | 77.08% | 66.32% | 35.0 | $1.86 |
| `openai/gpt-4.1` | **OpenRouter** | 70.36% | 72.75% | 84.78% | 63.08% | 71.43% | 85.42% | 72.07% | 2.0 | $7.05 |
| Hand-tuned `upgraded_regex_v3` | Local CPU | 72.46% | 72.46% | 84.96% | 60.00% | 74.29% | 79.17% | 73.51% | 0.0 | $0.00 |
| `anthropic/claude-haiku-4.5` | **OpenRouter** | 72.75% | 75.75% | 83.17% | 63.08% | 78.10% | 77.08% | 74.33% | 18.0 | $6.15 |
| `Pasal-CrossRef-Qwen3-4B` (V3 ref, 3s) | HF Jobs H200 | 85.23% | 88.52% | 92.06% | 76.92% | 92.38% | 85.42% | 86.79% | 0.0 | $0.07 |
| **Pasal-CrossRef-Ministral-3-14B (3s)** | **Halo 1.3.1 LoRA** | **88.92%** | **92.22%** | **94.55%** | **82.56%** | **92.06%** | **89.58%** | **89.66%** | **0.0** | **$2.24* / $0.19†** |

<sub>*Measured unoptimized eager BF16 `transformers` on Modal 1× H200 (`$6.39/hr` all-in). †Projected 14B hosted-tier equivalence applying Mistral's measured OpenRouter `ministral-14b-2512` blended token rate (`$0.0694/M` tokens) to our tuned model's `24.6%` shorter outputs (vLLM serving not yet measured on 14B).</sub>

- **Dev-set stage selection (`2025 dev_gold`, `n = 212`, 3 seeds — before touching 2026 test):** We trained BOTH Stage-1 Halo SFT (`r=64`, `488 MB`) and Stage-2 Balanced DPO + exact mathematical `r=96` LoRA stack (`731 MB`, GPU `ΔW max_abs_diff = 1.863e-09`). Unlike `Qwen3-4B` (where DPO added `+1.60 pp` on top of SFT), `Ministral-3-14B` already hit **89.94% GrndEM / 94.94% F1 / 84.20% Hard / 100.0% RawJSON / 0 FSelf** after Stage-1 SFT vs Stage-2 DPO `r=96` **89.78% GrndEM / 94.35% F1 / 83.91% Hard / 99.84% RawJSON / 0 FSelf** (`-0.16 pp`, `p=0.606`). We followed our strict Gate-1 dev rule and released the stronger, cleaner `r=64` adapter while documenting the full DPO + `r=96` stack ablation in [WRITEUP.md](pasal_crossref/WRITEUP.md).
- **OpenRouter Exhaustive Error Audit (`anthropic/claude-sonnet-4.6`, `50/50` seed-42 misses, `$0.55`):** `30%` (`15/50`) are strict `quote_boundary_only` misses on semantically correct links, `26%` (`13/50`) issuer/field errors, `22%` (`11/50`) precision extras, `16%` (`8/50`) recall misses, `4%` (`2/50`) relation/scope errors, and `2%` (`1/50`) parse error.

---

## How to reproduce

```bash
# Single-command SHA-256 verified reproduction on 1x H200 inside public.ecr.aws/whitecircle/halo:hopper-1.3.1 (~32 min)
bash -c 'curl -fsSL https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Ministral/resolve/93737b970bde8e978b8511c22a589e9c6c42083c/reproduce.pyz -o /tmp/pasal_reproduce.pyz && echo "268abc55cb0f4127b6c7cd9772a24b7f0395bbcde41e6bd8d4133f84b5b0bc54  /tmp/pasal_reproduce.pyz" | sha256sum -c - && python3 /tmp/pasal_reproduce.pyz'

# Or run full training (~115 min), 3-seed eval, and OpenRouter Frontier audit from branch pasal-mistral-crossref:
bash competition/pasal_crossref/train.sh
bash competition/pasal_crossref/evaluate.sh
ADAPTER_ID="" bash competition/pasal_crossref/evaluate.sh
python3 competition/pasal_crossref/openrouter_bench.py --out-dir /tmp/or_bench
```

## What it builds on

- White Circle Halo 1.3.1 (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`): [https://github.com/whitecircle/halo](https://github.com/whitecircle/halo)
- Base model (Apache-2.0): [https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16)
- Frozen datasets: [https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID), [https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026)
- OpenRouter multi-lab benchmarking & error auditing: [https://openrouter.ai](https://openrouter.ai)

## Limits

- **Serving latency & cost:** Unoptimized eager BF16 `transformers` serving on 1× H200 was measured at `$2.24/1k` articles (`0.79 art/s`); `$0.19/1k` is a projected hosted 14B-tier rate equivalence rather than a directly measured vLLM throughput benchmark.
- **General-skill trade-offs (100 controls, 3 seeds):** `general/tools` and `fresh/tools` rose `0% → 100%`, `knowledge` stayed near baseline (`88.3% → 85.0%`), while `instructions` dipped `73.3% → 63.3%` and `math` strict formatting dropped `61.7% → 20.0%` (`56.7%` extracted answer accuracy).
- **Gold provenance & hardest slice:** `84.2%` of 2026 gold labels derive from 3-teacher open-weight consensus/blinded pick (including same-family `Mistral-Small-3.2-24B`); `blinded_adj:custom` (`n=61`, where all 3 teachers scored 0% EM) provides non-circular validation, and independent Indonesian lawyer inter-annotator agreement is not yet completed. Hardest remaining slice: `hard:pasal_perubahan_quoted_ref` (`45.0%` EM).

## Acknowledgment

- Rules read and accepted by: `@ilhamfp`, 2026-12-14
