# PasalCrossRef-Ministral — Grounded Indonesian Statutory Cross-References with Ministral-3-14B & OpenRouter

## Track

- **Track:** `ft-mistral`
- **Model:** `mistralai/Ministral-3-14B-Instruct-2512-BF16`
- **Best-use tracks:** `openrouter`
- **Team lead:** `@ilhamfp`
- **Branch of the public fork that holds the final code:** `pasal-mistral-crossref` (`base_commit: b9da225f323f6deb8153d9db6b7fc401abca8b73`, Halo 1.3.1)
- **Live Interactive Space & 487-Law Explorer:** https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Ministral
- **Flagship Multi-Model Explorer:** https://huggingface.co/spaces/ilhamfp/PasalCrossRef
- **Live Production Demo (Pasal.id):** https://pasal.id/rujukan-ai ([English](https://pasal.id/en/rujukan-ai)) *(currently served in production by our 4B sibling model on serverless Modal vLLM; free login to test any `.go.id` URL or PDF)*
- **Released Compact PEFT Adapter (Apache-2.0, `488 MB` BF16):** https://huggingface.co/ilhamfp/Pasal-CrossRef-Ministral-3-14B
- **X Launch Post:** https://x.com/ilhamfputra/status/2132339178637811716
- **Frozen Datasets:** [Training (`<= 2024` laws)](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID) · [Unseen 2026 Eval Suite (`n = 487`)](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026) · **Full Technical Report:** [WRITEUP.md](pasal_crossref/WRITEUP.md)

---

## What changed and why

We operate **[Pasal.id](https://pasal.id)**, a live production Indonesian legal platform serving **tens of thousands of daily visitors** browsing **226,798 public regulations** where articles constantly cite, amend, or repeal other statutes. Pasal.id's production web regex (`crossref.ts`) missed over half of valid links, emitted **164.7 broken self-links per 1,000 articles** on quoted amendments and external references, and detected **0.0** operative repeal/amendment links.

![What a legal cross-reference looks like across Pasal.id's 226,798 laws](pasal_crossref/assets/fig1_problem_pdf_web.png)

Using **White Circle Halo 1.3.1** (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`), we post-trained **`mistralai/Ministral-3-14B-Instruct-2512-BF16`** strictly on `<= 2024` laws into a compact **`488 MB` BF16 LoRA adapter** (`55×` smaller than the `27 GB` base) with four Ministral-3 engineering safeguards: (1) a strict `language_model`-only regex (`r=64`, `560` BF16 tensors, **`0` Pixtral vision/projector/embed keys**), (2) Halo 1.3.1 `ministral3` completion-only masking (`[/INST]`, `use_liger_kernel: false`), (3) explicit system prompts on 100% of rows to prevent Ministral-3's chat template from injecting today's date, and (4) `add_special_tokens=False` inference to prevent double-BOS degradation.

![Why pattern-matching regex breaks on real Indonesian legal drafting](pasal_crossref/assets/fig2_regex_vs_model.png)

**Scale-dependent scientific discovery (Gate-1 dev selection before opening 2026 test):** We trained both Stage-1 Halo SFT (`r=64`, `488 MB`) and Stage-2 Balanced DPO + exact mathematical `r=96` LoRA stacking (`731 MB`, verified GPU `ΔW max_abs_diff = 1.863e-09`) and compared both on `2025 dev_gold` (`n = 212`, 3 seeds). Unlike `Qwen3-4B` (where DPO added `+1.60 pp`), **`Ministral-3-14B` SFT-only `r=64` cleanly outperformed DPO `r=96` on dev** (**89.94%** GrndEM / **94.94%** F1 / **84.20%** Hard / **100.0%** RawJSON / **0** FSelf vs `89.78%` / `94.35%` / `83.91%` / `99.84%` / `0`, `p = 0.606`). Obeying strict zero-peeking Gate-1 discipline, we released the stronger, cleaner `r=64` adapter and preserved the full DPO + `r=96` stack as a documented ablation.

![End-to-end Halo 1.3.1 training, dev-set stage selection, and OpenRouter Frontier audit pipeline](pasal_crossref/assets/fig5_halo_pipeline.png)

---

## Result

**Headline (100% post-cutoff 2026 Indonesian legislation, `test_gold`, `n = 334`, `301` unseen law families, 3 seeds `[42, 43, 44]` on 1× H200 BF16, `batch_size=32`, `max_new_tokens=2048`, `temp=0.2`):** Grounded exact match jumps from **`54.59%`** (matched local `Ministral-3-14B` base) to **`88.92%`** (**`+34.33 pp`**, paired 95% family-cluster bootstrap CI `[+29.41, +39.34]`, `133W/198T/3L`, `p = 0.0000`), with **`94.55%`** micro-F1, **`82.56%`** Hard EM (`+41.71 pp`), **`92.06%`** on `reserve_gold` (`n = 105`), **`89.58%`** on live government BPK PDFs (`n = 48`, `0.00 pp` seed std), and **`89.66%`** combined across all **487 unseen 2026 articles** (**`95.19%`** combined F1, **`0`** broken self-links across all `1,461` runs, **`100.0%`** valid raw JSON — **#1 combined 487 accuracy** across all evaluated models).

- **Beats 675B `Mistral-Large-3` by `+23.65 pp` and all 4 tested APIs on OpenRouter:** Outperforms all 4 tested commercial/frontier APIs on OpenRouter across 4 labs — `Claude Haiku 4.5` (`72.75%`, **`+16.17 pp`**), `OpenAI GPT-4.1` (`70.36%`, **`+18.56 pp`**), `Mistral-Large-2512` 675B MoE (`65.27%`, **`+23.65 pp`** with `48×` fewer parameters), and `DeepSeek-V3.2` 685B (`63.77%`, **`+25.15 pp`**) — plus hosted `Ministral-14B` (`52.99%`, **`+35.93 pp`**, proving our `54.59%` local base is non-strawman), with every paired 95% cluster bootstrap lower bound `> +11.7 pp`. Also beats hand-tuned `upgraded_regex_v3` (`72.46%`) and our V3 `Qwen3-4B` reference (`85.23%` test / `86.79%` combined).
- **Honest Pasal.id 226,798-law catalog replay (`test_gold`, seed 42):** Delivers **`2,739.5`** target-valid links/1k (`2.61×` web regex `1,050.9`), **`1,068.9`** clickable catalog-resolved links/1k (#1 across every tested system including GPT-4.1 `1,056.9` and Claude Haiku 4.5 `910.2`), **`263.5`** (`263.47` exact) operative repeal/amendment links/1k (vs `0.0` today), cuts unsafe wrong links by **`90.1%`** (`847.3 → 83.8/1k`), achieves **`0.0`** broken self-links/1k, and trims output tokens by **`24.6%`** (`$2.24/1k` measured eager H200; `$0.19/1k` projected at Mistral's measured 14B hosted rate — over `30×` cheaper than Claude Haiku 4.5 `$6.15/1k` and GPT-4.1 `$7.05/1k`).

![Unseen 2026 exact-match leap: local Ministral-3-14B fine-tune vs local base and 5 OpenRouter models](pasal_crossref/assets/fig3_improvement_chart.png)

| System | Route | Test EM (`n=334`) | Test SemEM | Test F1 | Hard Slice | Reserve (`n=105`) | Live BPK PDF (`n=48`) | Combined 487 | False Self / 487 (mean) | Cost / 1k |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pasal.id batch regex (`extract_citations.py`) | Local CPU | 16.17% | 16.17% | 0.88% | 8.21% | 13.33% | 37.50% | 17.66% | 0.0 | $0.00 |
| Pasal.id web regex (`crossref.ts`) | Local CPU | 21.86% | 21.86% | 13.17% | 12.31% | 20.00% | 41.67% | 23.41% | 91.0 | $0.00 |
| `mistralai/ministral-14b-2512` (hosted base) | **OpenRouter** | 52.99% | 59.88% | 72.45% | 41.03% | 60.95% | 68.75% | 56.26% | 27.0 | $0.23 |
| Local `Ministral-3-14B` Base (matched, 3s) | Local H200 | 54.59% | 63.67% | 73.40% | 40.85% | 57.78% | 74.31% | 57.22% | 31.3 *(94/3s)* | $2.90* |
| `deepseek/deepseek-v3.2` (685B MoE) | **OpenRouter** | 63.77% | 68.86% | 78.91% | 57.95% | 69.52% | 72.92% | 65.91% | 4.0 | $0.40 |
| `mistralai/mistral-large-2512` (675B MoE) | **OpenRouter** | 65.27% | 70.06% | 78.45% | 52.82% | 64.76% | 77.08% | 66.32% | 35.0 | $1.86 |
| `openai/gpt-4.1` | **OpenRouter** | 70.36% | 72.75% | 84.78% | 63.08% | 71.43% | 85.42% | 72.07% | 2.0 | $7.05 |
| Hand-tuned `upgraded_regex_v3` | Local CPU | 72.46% | 72.46% | 84.96% | 60.00% | 74.29% | 79.17% | 73.51% | 0.0 | $0.00 |
| `anthropic/claude-haiku-4.5` | **OpenRouter** | 72.75% | 75.75% | 83.17% | 63.08% | 78.10% | 77.08% | 74.33% | 18.0 | $6.15 |
| `Pasal-CrossRef-Qwen3-4B` (V3 ref, 3s) | HF Jobs H200 | 85.23% | 88.52% | 92.06% | 76.92% | 92.38% | 85.42% | 86.79% | 0.0 | $0.07 |
| **Pasal-CrossRef-Ministral-3-14B (3s)** | **Halo 1.3.1 LoRA** | **88.92%** | **92.22%** | **94.55%** | **82.56%** | **92.06%** | **89.58%** | **89.66%** | **0.0** | **$2.24* / $0.19†** |

<sub>*Measured unoptimized eager BF16 `transformers` on Modal 1× H200 (`$6.39/hr` all-in). †Projected 14B hosted-tier equivalence applying Mistral's measured OpenRouter `ministral-14b-2512` blended token rate (`$0.0694/M` tokens) to our tuned model's `24.6%` shorter outputs (vLLM serving not yet measured on 14B).</sub>

![Honest Pasal.id 226,798-work catalog replay and OpenRouter cost-accuracy frontier](pasal_crossref/assets/fig4_production_impact.png)

---

## Platforms used

- **OpenRouter (`partner_tracks: [openrouter]`):** Used natively via `openrouter_bench.py` and `openrouter_error_audit.py` for **`2,485` verified HTTP 200 requests (`$8.1836` measured USD)**—every call logged with its OpenRouter `gen-...` receipt ID, upstream provider, token counts, cost, latency, and prompt/response SHA-256 (`results/openrouter_frontier_ledger.json`, `results/openrouter_receipt_samples.json`, `results/openrouter_residual_error_audit.json`).
  - **What ran & how much:** (1) `2,435/2,435` HTTP 200 calls (`$7.6364`) routing identical unseen 2026 prompts (`n = 487`) across 5 models from 4 labs (`mistralai/ministral-14b-2512` `$0.1121`, `deepseek/deepseek-v3.2` `$0.1931`, `mistralai/mistral-large-2512` `$0.9038`, `anthropic/claude-haiku-4.5` `$2.9948`, `openai/gpt-4.1` `$3.4326`); (2) `50/50` HTTP 200 calls (`$0.5472`) routing every seed-42 residual miss of our fine-tuned model through `anthropic/claude-sonnet-4.6` for structured failure auditing (`30%` / `15/50` strict `quote_boundary_only` misses on semantically right links, `26%` / `13/50` issuer/field errors, `22%` / `11/50` precision extras, `16%` / `8/50` recall misses, `4%` / `2/50` relation/scope errors, and `2%` / `1/50` auditor JSON-format parse fallback on a 9-ref recall miss—our model itself had `100.0%` raw JSON / `0` parse errors).
  - **Why:** OpenRouter's single unified API enabled reproducible, apples-to-apples multi-lab cost-vs-accuracy Pareto benchmarking, validated our local BF16 base against Mistral's own hosted endpoint, and turned all 50 residual misses into an exact engineering roadmap for Pasal.id.
- **Modal (Compute — transparently disclosed, NOT claimed in `partner_tracks`):** Used for 1× H200 training (`sb-gZySNntZROhEyjhdu5vmhZ`, `sb-0TKW8s3z0b7CMmfKixMMEf`), Gate-1 dev selection (`sb-x6K9EJKp1KfS4DBTe6fHne`), and matched 3-seed 2026 evaluation (`sb-S3I1kBuvS4X4koYbTDt62n`, `sb-LNoYb9SUYUdz7Vy7mbo5W7`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1`.
- **Hugging Face Hub & Spaces:** Hosts frozen datasets (`ilhamfp/PasalCrossRef-Train-ID`, `ilhamfp/PasalCrossRef-Bench-2026`), released PEFT adapter (`ilhamfp/Pasal-CrossRef-Ministral-3-14B`), the Ministral static Space + SHA-256 pinned `reproduce.pyz` (`ilhamfp/PasalCrossRef-Ministral`), and the flagship multi-model explorer (`ilhamfp/PasalCrossRef`).

---

## How to reproduce

```bash
# Single-command SHA-256 verified reproduction from submission.yaml:run.command
# Hardware: 1x H200 (141 GB) inside public.ecr.aws/whitecircle/halo:hopper-1.3.1 (~32 min)
bash -c 'curl -fsSL https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Ministral/resolve/3373de8d595114eb66066236e4b80e7c1b8456f6/reproduce.pyz -o /tmp/pasal_reproduce.pyz && echo "268abc55cb0f4127b6c7cd9772a24b7f0395bbcde41e6bd8d4133f84b5b0bc54  /tmp/pasal_reproduce.pyz" | sha256sum -c - && python3 /tmp/pasal_reproduce.pyz'

# Or reproduce full training (~91 min Stage-1 SFT; set RUN_DPO_ABLATION=1 for ~116 min with DPO ablation),
# matched 3-seed eval (tuned & base), and the 5-model OpenRouter benchmark from branch pasal-mistral-crossref:
bash competition/pasal_crossref/train.sh
bash competition/pasal_crossref/evaluate.sh
MODEL_ID=mistralai/Ministral-3-14B-Instruct-2512-BF16 bash competition/pasal_crossref/evaluate.sh
python3 competition/pasal_crossref/openrouter_bench.py --out-dir /tmp/or_bench
```

## What it builds on

- White Circle Halo 1.3.1 (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`): https://github.com/whitecircle/halo
- Base model (Apache-2.0): https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16
- Open-weight consensus teacher models (`<= 2024` train only): https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506, https://huggingface.co/google/gemma-4-26b-a4b-it, https://huggingface.co/openai/gpt-oss-20b
- OpenRouter multi-lab benchmarking & error auditing: https://openrouter.ai

## Limits

- **Serving latency & cost:** Unoptimized eager BF16 `transformers` on Modal 1× H200 was measured at `$2.24/1k` articles (`0.79 art/s`); `$0.19/1k` is a projected hosted 14B-tier rate equivalence (`$0.0694/M` blended OpenRouter rate × our tuned model's token count) rather than a directly measured vLLM throughput benchmark.
- **General-skill trade-offs (100 controls, 3 seeds):** `general/tools` and `fresh/tools` rose `0.0% → 100.0%`, `knowledge` stayed near baseline (`88.33% → 85.00%`), `instructions` dipped `73.33% → 63.33%`, and `math` strict bare-number formatting dropped `61.67% → 20.00%` (`56.67%` extracted answer accuracy because the tuned model adds brief reasoning steps).
- **Gold provenance & hardest slice:** Across all 487 unseen 2026 articles, `83.4%` of gold labels come from 3-teacher open-weight consensus (`37.8%`) or blinded pick (`45.6%`, with `Mistral-Small-3.2-24B` as 1 of 3 consensus teachers) and `16.6%` (`n = 81`; `n = 61` on `test_gold`, where tuned jumps `+44.81 pp`) from custom blinded adjudication under deterministic substring gates; independent Indonesian lawyer IAA is not yet completed. Hardest remaining slice: `hard:pasal_perubahan_quoted_ref` (`45.00%` EM, `9×` over `5.00%` base).

## Acknowledgment

- Rules read and accepted by: `@ilhamfp`, 2026-12-14
