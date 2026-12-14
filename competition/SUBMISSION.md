# PasalCrossRef Stage-3 GRPO — Verifiable & White Circle Policy-Grounded Statutory Cross-References

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3-4B-Instruct-2507` → [`ilhamfp/Pasal-CrossRef-Qwen3-4B-GRPO`](https://huggingface.co/ilhamfp/Pasal-CrossRef-Qwen3-4B-GRPO) (Apache-2.0)
- Category (optimization tracks): N/A (post-training track)
- Reference row (optimization tracks): N/A (post-training track)
- Best-use tracks: `firecrawl`, `white-circle`
- Team lead: `@ilhamfp`
- Branch of the public fork that holds the final code: `pasal-hf-crossref-grpo`
- Flagship Space: [`https://huggingface.co/spaces/ilhamfp/PasalCrossRef`](https://huggingface.co/spaces/ilhamfp/PasalCrossRef)
- Live Production App: [`https://pasal.id/rujukan-ai`](https://pasal.id/rujukan-ai) (live `.go.id` regulation URL parsing via Firecrawl v2, PDF upload, and article checker backed by Pasal.id's 226,798-law catalog)
- Announcement Post (X): [`https://x.com/ilhamfputra/status/2132339178637811716`](https://x.com/ilhamfputra/status/2132339178637811716)

## What changed and why

We built and deployed an end-to-end **3-stage Halo 1.3.1 post-training pipeline** — **Stage-1 Halo SFT → Stage-2 Zero-Skew DPO → Stage-3 Verifiable + White Circle Policy Offline GRPO** — for **[Pasal.id](https://pasal.id)**, our live production Indonesian legal platform serving **tens of thousands of daily visitors** browsing **226,798 public regulations**. Trained strictly on `<=2024` statutes (`0%` 2025/2026 leakage, `0%` adjudicator circularity) and evaluated on **487 strictly post-cutoff 2026 articles** across `416` disjoint law families (including `16` live 2026 BPK PDFs harvested directly via Firecrawl v2), our 4B model replaces brittle regex (`165` broken self-links/1k, `0` operative repeal/amendment links) with verbatim-grounded structured JSON extraction (`competition/pasal_crossref/recipe_grpo.yaml`, `train.sh`, `whitecircle_policies.json`, `whitecircle_reward_config.yaml`, `data_pipeline/prepare_grpo_v2.py`).

Two technical findings made Stage-3 Offline GRPO work cleanly on top of a strong DPO model:

1. **White Circle as a blind teacher-noise filter (`65.6×` false self-link catch rate):** After sampling `K=8` on-policy rollouts (`37,704` completions across 3 HF Jobs H200 vLLM waves) and scoring `1,066` unique hard completions (`3,198` training events) via `halo run score-offline-grpo` against our custom 5-policy `PasalCrossRef Legal Grounding` checklist, White Circle flagged only **0.97%** of exact completions (**99.03% specificity**, `n = 720`) vs **20.69%** of wrong completions (**21.3×**), **24.53%** of quote-error completions (**25.3×**), and **63.64%** of false self-links (**65.6×**) — without ever seeing gold labels. That blind signal exposed **`63` noisy 2-of-3 teacher groups** where archaic teacher consensus conflicted with statutory grounding; purging them into our zero-noise, zero-skew dataset (`ilhamfp/PasalCrossRef-GRPO-Train-ID`, `200` K=8 groups = `1,600` completions) lifted 2025 `dev_gold` EM by **+1.88 pp** (`85.38% → 87.26%`).
2. **`prob_weighted` gradient damping on sharp SFT+DPO models:** Under Halo's `policy_gradient_formulation: prob_weighted`, sharp Stage-2 policies ($\log \pi \approx -0.01$) dampen effective gradient scale by $\pi(1-\pi) \approx 0.01$. Run 1 (`lr=4e-6`, `1.0` epoch) barely moved (`kl_mean ≈ 0.0002`, `85.38%` dev EM). Scaling to `lr=1.5e-5`, `kl_beta=0.05`, `best_completion_emphasis=1.5`, `1.5` epochs (`150` steps, `dapo`, `quantile_norm`, `initial_min_log_prob=-0.5`, `use_chunked_grpo_logprobs=true`, LoRA `r=32`) combining $r_{\text{det}} + 0.5 \cdot r_{\text{whitecircle}}$ hit optimal KL calibration (`pos_kl=0.0029`, `neg_kl=0.0150`) with zero catastrophic forgetting.
3. **Honest division of labor (DPO accuracy saturation vs GRPO policy compliance):** Stage-2 Zero-Skew DPO already saturates raw extraction accuracy on 2026 `test_gold` (`85.03% → 85.73%`, `+0.70 pp`, `p = 0.2214` at `n = 334`; **86.53%** H200 vLLM greedy). Stage-3 Verifiable + White Circle GRPO's decisive impact is on **policy compliance, verbatim grounding, and hard statutory chains**: cutting live White Circle policy violations by **-25.0%** vs DPO on unseen 2026 `test_gold` (**-92.3%** vs base; **-42.9%** on 2025 `dev_gold`), cutting verbatim quote-only misses by **-30.0%** (`10 → 7`), lifting `hard:amend_chain` by **+10.53 pp** (`68.42% → 78.95%`), lifting Firecrawl-verified EM by **+1.47 pp** (`86.44% → 87.91%`), halving 3-seed SD (`1.04 → 0.46 pp`), and maintaining **0 broken self-links** across all `1,461` unseen 2026 runs (`487 × 3` seeds).

![Accuracy jump on unseen 2026 Indonesian regulations](pasal_crossref/assets/fig3_improvement_chart.png)

## Result

- **Headline metric:** Grounded exact match on 100% post-cutoff 2026 Indonesian legislation (`test_gold`, `n = 334`, `301` law families): **28.7425% → 85.7285%** (**+56.99 pp**, 95% law-family cluster bootstrap CI `[+51.61, +62.13]`, `197W/137T/0L`, `p < 1e-5`).
- **Conditions:** Matched 3-seed Halo 1.3.1 evaluation inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1` on 1× H200, BF16, `batch_size=32`, seeds `42/43/44`, `temperature=0.2, top_p=0.95, top_k=64, max_new_tokens=2048` (`256` for `100` general controls).

| System | `test_gold` EM (`334`) | `test_gold` F1 | Firecrawl-Verif EM (`204`) | `reserve_gold` EM (`105`) | Firecrawl Live PDF (`48`) | Combined 487 EM | False Self (`487`) | Live WC Viol (`test` s42) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pasal.id legacy `extract_citations.py` / `crossref.ts` | 16.17% / 21.86% | 0.88% / 13.17% | 20.10% / 25.00% | 13.33% / 20.00% | 37.50% / 41.67% | 17.66% / 23.41% | 0 / 91 | — |
| Untouched `Qwen3-4B` (matched Halo 1.3.1, 3s) | 28.74% | 46.82% | 29.90% | 26.35% | 44.44% | 29.77% | 86 | 70.06% (234) |
| 6–8× larger zero-shot (`Qwen3-32B` / `Mistral-24B` / `Gemma-4-26B`) | 52.69% / 67.37% / 72.16% | 68.63% / 78.73% / 80.89% | 50.98% / 65.69% / 72.06% | 56.19% / 71.43% / 80.00% | 60.42% / 77.08% / 81.25% | 54.21% / 69.20% / 74.74% | 49 / 61 / 17 | — |
| Fixed non-strawman `upgraded_regex_v3` | 72.46% | 84.96% | 73.04% | 74.29% | 79.17% | 73.51% | 0 | — |
| Halo Stage-1 SFT (`r=64`, 3s) | 83.63% | 90.19% | 84.97% | 92.38% | 85.42% | 85.69% | 0 | — |
| Stage-2 Zero-Skew DPO (matched Halo 1.3.1, 3s) | 85.03% | **91.93%** | 86.44% | **91.75%** | **85.42%** | 86.52% | **0** | 7.19% (24) |
| **Stage-3 Verifiable + WC GRPO (matched Halo 1.3.1, 3s)** | **85.73%** | 90.85% | **87.91%** | 90.16% | **85.42%** | **86.65%** | **0** | **5.39% (18)** |
| **Stage-3 GRPO (HF Jobs H200 vLLM greedy, `$0.0697/1k`)** | **86.53%** | 91.38% | **88.73%** | 91.43% | **85.42%** | **87.47%** | **0** | 5.69% (19) |

- **Additional verified slices:** `test_gold` SemEM `30.94% → 87.92%`, TgtEM `35.93% → 89.92%`, RepEM `45.32% → 97.60%`, HardEM `16.92% → 77.27%`; 2025 `dev_gold` (`n = 212`, 3s matched 1.3.1) GrndEM `85.69% → 87.26%` (`+1.57 pp`), F1 `91.70% → 93.15%` (`+1.45 pp`), White Circle violations `3.30% → 1.89%` (**`-42.9%`**).
- **Pasal.id production catalog replay (`226,798` works, seed 42):** Stage-3 GRPO lifts target-valid links to **2,667.7/1k** (`+21.0/1k` vs DPO; **2,673.7/1k** vLLM greedy), exact catalog matches to **1,000.0/1k** (**1,009.0/1k** vLLM greedy), operative repeal/amendment links to **239.5/1k** (**242.5/1k** vLLM vs `0.0` legacy), and **0.0** false self-links/1k at **$0.0697/1k** (`17.94 art/s` on 1× H200 vLLM; **$0.0645/1k** with fast zero-ref router).
- **General controls (`100 × 3` seeds, 0% overlap with preservation rows):** `general/tools` **100.0%**, `fresh/tools` **100.0%** (`+10.0 pp` vs base `90.0%`), `general/knowledge` **85.0%** (`+1.67 pp` vs base, `0` regression vs DPO), `general/instructions` **65.0%** (`+25.0 pp` vs base; DPO `66.67%`), `general/math` **65.0% strict / 70.0% extracted** (base `0.0% / 95.0%`; DPO `66.67% / 71.67%`).

![Production impact on Pasal.id's 226,798-law catalog and White Circle audit](pasal_crossref/assets/fig4_production_impact.png)

## Platforms used

- **Hugging Face Jobs & Hub (`ft-hf`):** **38 completed 1× H200 runs** (`28` Stage-1/2 V3 runs, `693.5` GPU min + `10` Stage-3 GRPO runs, `183.95` GPU min; full ledger in `results/ws1_compute_cost_ledger.json` and `results/v3_hf_jobs_cost_ledger.json`) covering 3-family open teacher consensus, 3-wave vLLM `K=8` rollouts (`37,704` completions), Halo 1.3.1 SFT/DPO/Offline GRPO training, dev gates, and batch vLLM serving (**`$0.0697/1k`**). All checkpoints (`ilhamfp/Pasal-CrossRef-Qwen3-4B-GRPO`, `ilhamfp/Pasal-CrossRef-Qwen3-4B`, `ilhamfp/Pasal-CrossRef-Qwen3-4B-SFT`), datasets (`PasalCrossRef-Train-ID`, `PasalCrossRef-GRPO-Train-ID`, `PasalCrossRef-Bench-2026`), and the interactive explorer Space ([`ilhamfp/PasalCrossRef`](https://huggingface.co/spaces/ilhamfp/PasalCrossRef)) are public Apache-2.0 on HF Hub.
- **Firecrawl v2 (`firecrawl`):** `~762` credits used to natively parse **`16` strictly disjoint live 2026 BPK PDFs** across `8` regulatory tiers into **`48` zero-DB evaluation units** (`firecrawl_live_2026_gold.jsonl`), live-verify `259/413` held-out 2026 regulation URLs (`191` test works / `204` items where GRPO hits **87.91%** EM, `+1.47 pp` vs DPO), and power live `.go.id` regulation URL parsing in production at [`https://pasal.id/rujukan-ai`](https://pasal.id/rujukan-ai).
- **White Circle Halo 1.3.1 & live Policy API (`white-circle`):** Native Halo 1.3.1 SFT, Zero-Skew DPO, and `dapo`+`quantile_norm` Offline GRPO training, paired with a custom 5-policy `PasalCrossRef Legal Grounding` checklist (`whitecircle_policies.json`, `region=us`) executed via `halo run create-whitecircle-policies` and `halo run score-offline-grpo` (`9,120` total events across `3,040` completions, `0` dropped; live `/billing/usage` verified at `3,059` billed assistant responses / `$0.00` under the `$499.93` promo pool) — acting simultaneously as a blind teacher-noise filter (`99.03%` specificity vs `21.3×–65.6×` error catch rate), a live GRPO reward (`r_det + 0.5 * r_wc`), and a held-out policy-compliance audit (`70.06% → 7.19% → 5.39%`, `-92.3%` vs base / `-25.0%` vs DPO).
- **Compute transparency note:** Final matched 3-seed 2026 evaluation ran on Modal 1× H200 (`9` parallel per-seed sandboxes inside the exact same `public.ecr.aws/whitecircle/halo:hopper-1.3.1` container, `123.83` GPU min) after HF Jobs pre-paid credits depleted; Modal is disclosed transparently and **not** claimed in `partner_tracks`.

## How to reproduce

```bash
bash -c 'curl -fsSL https://huggingface.co/spaces/ilhamfp/PasalCrossRef/resolve/22394cd9f9df56b46b15bbc26186eabbe36a5708/reproduce.pyz -o /tmp/pasal_reproduce.pyz && echo "5bb4e4adf3787a9afa5a68caaf9d9b73c3390fb4525a95b3bf5391aed16f4391  /tmp/pasal_reproduce.pyz" | sha256sum -c - && python3 /tmp/pasal_reproduce.pyz'
```

Needs **1× H200** GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (~33 minutes for all 487 unseen 2026 items + 100 controls across 3 seeds). Training reproduces end-to-end via `bash competition/pasal_crossref/train.sh` (~87 minutes on 1× H200, SHA-256 dataset verification + `--report_to=none`). Full writeup and audit artifacts in [WRITEUP.md](pasal_crossref/WRITEUP.md).

## What it builds on

- https://github.com/whitecircle/halo
- https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507
- https://huggingface.co/ilhamfp/Pasal-CrossRef-Qwen3-4B
- https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID
- https://huggingface.co/datasets/ilhamfp/PasalCrossRef-GRPO-Train-ID
- https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026
- https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506
- https://huggingface.co/google/gemma-4-26b-a4b-it
- https://huggingface.co/openai/gpt-oss-20b

## Limits

Stage-2 Zero-Skew DPO already approaches the ceiling on raw 2026 extraction exact match (`85.03% → 85.73%`, `+0.70 pp`, `p = 0.2214` at `n = 334`, directionally positive across both 3-seed and vLLM greedy `86.53%` runs but not independently crossing `p < 0.05`). While Stage-3 GRPO delivers clear gains on White Circle policy compliance (`-25.0%` violations on `test_gold`, `-42.9%` on `dev_gold`), verbatim quote-only misses (`-30.0%`), `hard:amend_chain` (`+10.53 pp`), Firecrawl-verified EM (`+1.47 pp`), and 3-seed variance (`1.04 → 0.46 pp`), it introduces minor secondary trade-offs on `test_gold` 3-seed micro-F1 (`-1.09 pp` from 2 long `coord_list`/`mengingat` items on seeds 43/44), `reserve_gold` 3-seed EM (`-1.59 pp`, `0W/103T/2L`; `91.43%` vLLM), seed-42 `T=0.2` replay `Unsafe/1k` (`143.7 → 161.7`, though greedy vLLM drops `Unsafe/1k` to `137.7`), and 1-prompt shifts on `general/instructions` and `general/math` controls. Independent human Indonesian lawyer inter-annotator agreement remains future work.

## Acknowledgment

- Rules read and accepted by: `@ilhamfp`, 2026-12-14
