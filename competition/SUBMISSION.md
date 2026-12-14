# PasalCrossRef Stage-3 GRPO — Verifiable & White Circle Policy-Grounded Statutory Cross-References

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507`
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A (post-training track)
- Best-use tracks: `firecrawl`, `white-circle`
- Team lead: `@ilhamfp`
- Branch of the public fork that holds the final code: `pasal-hf-crossref-grpo`

## What changed and why

We upgraded our flagship **[Pasal.id](https://pasal.id)** legal cross-reference extractor (`Qwen/Qwen3-4B-Instruct-2507`, indexing **226,798** Indonesian public regulations) from Stage-1 SFT + Stage-2 Zero-Skew DPO to a full **3-stage Halo 1.3.1 post-training pipeline** adding **Stage-3 Verifiable + White Circle Policy Offline GRPO** (`competition/pasal_crossref/recipe_grpo.yaml`, `train.sh`, `whitecircle_policies.json`, `whitecircle_reward_config.yaml`, `data_pipeline/prepare_grpo_v2.py`). We sampled on-policy `K=8` rollouts from the merged Stage-2 checkpoint on the hardest `<=2024` statutes, created a custom 5-policy Indonesian legal-grounding checklist via `halo run create-whitecircle-policies`, scored `1,066` unique hard completions (`3,198` training events) via `halo run score-offline-grpo` (`source: whitecircle`), used White Circle's blind checklist (`99.03%` specificity on exact vs `20.69%` wrong / `63.64%` false self-links) to purge noisy 2-of-3 teacher labels, and trained `dapo` + `quantile_norm` Offline GRPO (`kl_beta=0.05`, `lr=1.5e-5`, `1.5` epochs) combining deterministic `scorer.py` rewards with White Circle policy scores. On unseen 2026 legislation, Stage-3 GRPO lifts full-article exact match to **85.73%** (3-seed matched Halo 1.3.1; **86.53%** H200 vLLM greedy), cuts quote-only misses by **30.0%** (`10 -> 7`), jumps **+10.53 pp** on `hard:amend_chain` (`68.42% -> 78.95%`), maintains **0 broken self-links** across all `1,461` runs, and cuts live White Circle policy violations by **92.3%** vs base and **25.0%** vs Stage-2 DPO (`-42.9%` on 2025 `dev_gold`).

![Accuracy jump on unseen 2026 Indonesian regulations](pasal_crossref/assets/fig3_improvement_chart.png)

## Result

- **Headline metric:** Grounded exact match on 100% post-cutoff 2026 Indonesian legislation (`test_gold`, `n = 334`, `301` law families): **28.7425% -> 85.7285%** (**+56.99 pp**, 95% law-family bootstrap CI `[+51.61, +62.13]`, `197W/137T/0L`).
- **Conditions:** Matched 3-seed Halo 1.3.1 evaluation inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1` on 1× H200, BF16, `batch_size=32`, seeds `42/43/44`, `temperature=0.2, top_p=0.95, top_k=64, max_new_tokens=2048` (`256` for 100 general controls).
- `test_gold` (`n = 334`, 3 seeds): GrndEM `28.7425% -> 85.7285%` (`+0.70 pp` vs matched Stage-2 DPO `85.0299%`, `+0.50 pp` vs published Halo 1.3.0 `85.2295%`); SemEM `30.9381% -> 87.9242%`; TgtEM `35.9281% -> 89.9202%`; Micro-F1 `46.8233% -> 90.8458%` (vs matched DPO `91.9332%`, minor `-1.09 pp` trade-off); RepEM `45.3237% -> 97.6019%`; HardEM `16.9231% -> 77.2650%`; Firecrawl live-verified EM (`191` works / `204` items) `29.9020% -> 87.9085%` (`+1.47 pp` vs matched DPO `86.4379%`); vLLM H200 greedy `85.3293% -> 86.5269%` (`+1.20 pp`).
- `reserve_gold` (`n = 105`, 3 seeds): GrndEM `26.3492% -> 90.1587%` (vs matched DPO `91.7460%`, `0W/103T/2L` minor trade-off; vLLM greedy `91.4286%`), Micro-F1 `44.0316% -> 94.0594%`.
- `firecrawl_live_2026` (`n = 48`, 16 strictly disjoint BPK PDFs across 8 tiers, 3 seeds): GrndEM `44.4444% -> 85.4167%` (tied vs DPO `0W/48T/0L`), Micro-F1 `57.2098% -> 91.7333%` (vLLM greedy `93.9271%`).
- `combined_487` (`416` disjoint families, 3 seeds): GrndEM `29.7741% -> 86.6530%` (vLLM greedy `87.4743%`), **0** false self-links across all `1,461` runs.
- `dev_gold` (2025, `n = 212`, 3 seeds, matched Halo 1.3.1): GrndEM `85.6918% -> 87.2642%` (`+1.57 pp`), Micro-F1 `91.6978% -> 93.1523%` (`+1.45 pp`), false self-links `8 -> 3` (`-62.5%`).
- **Comparisons (`test_gold` GrndEM):** beats `upgraded_regex_v3` (`72.4551%`, `+13.27 pp`), `Qwen3-32B` (`52.6946%`, `+33.03 pp`), `Mistral-Small-3.2-24B` (`67.3653%`, `+18.36 pp`), `Gemma-4-26B-A4B` (`72.1557%`, `+13.57 pp`), and Stage-1 SFT (`83.6327%`, `+2.10 pp`).
- **Live White Circle 5-policy violation rate (seed 42, lower is better):** 2026 `test_gold` `70.06% (base) -> 7.19% (Stage-2 DPO) -> 5.39% (Stage-3 GRPO)` (**`-92.3%` vs base, `-25.0%` vs DPO**); 2025 `dev_gold` `3.30% -> 1.89%` (**`-42.9%` vs DPO**); `9,120` total events (`3,040` completions, `0` dropped).
- **General controls (`100 × 3` seeds):** `general/tools` `100.0% -> 100.0%`, `fresh/tools` `90.0% -> 100.0%`, `general/knowledge` `83.33% -> 85.0%`, `general/instructions` `40.0% -> 65.0%` (DPO `66.67%`), `general/math` `0.0% / 95.0% -> 65.0% strict / 70.0% extracted` (DPO `66.67% / 71.67%`).

![Production impact on Pasal.id's 226,798-law catalog and White Circle audit](pasal_crossref/assets/fig4_production_impact.png)

## How to reproduce

```bash
bash -c 'curl -fsSL https://huggingface.co/spaces/ilhamfp/PasalCrossRef/resolve/22394cd9f9df56b46b15bbc26186eabbe36a5708/reproduce.pyz -o /tmp/pasal_reproduce.pyz && echo "5bb4e4adf3787a9afa5a68caaf9d9b73c3390fb4525a95b3bf5391aed16f4391  /tmp/pasal_reproduce.pyz" | sha256sum -c - && python3 /tmp/pasal_reproduce.pyz'
```

Needs **1× H200** GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (~33 minutes for all 487 unseen 2026 items + 100 controls across 3 seeds). Training reproduces end-to-end via `bash competition/pasal_crossref/train.sh` (~87 minutes on 1× H200). Full details in [WRITEUP.md](pasal_crossref/WRITEUP.md).

## What it builds on

- https://github.com/whitecircle/halo
- https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- https://huggingface.co/ilhamfp/Pasal-CrossRef-Qwen3-4B
- https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID
- https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506
- https://huggingface.co/google/gemma-4-26b-a4b-it
- https://huggingface.co/openai/gpt-oss-20b

## Limits

Stage-3 GRPO improves primary `test_gold` GrndEM (`+0.70 pp` 3-seed, `+1.20 pp` vLLM greedy), Firecrawl-verified EM (`+1.47 pp`), `dev_gold` EM (`+1.57 pp`) and F1 (`+1.45 pp`), quote-only misses (`-30.0%`), and live White Circle policy compliance (`-25.0%` violations on `test_gold`, `-42.9%` on `dev_gold`), but introduces minor trade-offs on `test_gold` 3-seed micro-F1 (`-1.09 pp`), `reserve_gold` 3-seed EM (`-1.59 pp`, 2/105 items; `91.43%` vLLM), and 1-prompt shifts on `general/instructions` and `general/math` controls. The `+0.70 pp` delta over Stage-2 DPO on `test_gold` (`p = 0.2214`) is directionally consistent across 3-seed and vLLM runs but does not independently reach `p < 0.05` at `n = 334`. Independent human Indonesian lawyer inter-annotator agreement remains future work.

## Acknowledgment

- Rules read and accepted by: `@ilhamfp`, 2026-12-14
