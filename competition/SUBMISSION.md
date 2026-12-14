# PasalCrossRef-Muse — Grounded Indonesian Statutory Cross-References with a 549 MB Stacked Muse-Glimmer-30B Adapter

## Track

- **Track:** Meta Post-Training (`ft-meta`)
- **Model:** `meta-models/Muse-Glimmer-30B` (pinned revision `1297fd7dfeac4598948a5d15886968435c81c2b7`, Apache-2.0)
- **Partner tracks claimed:** None (`partner_tracks: []`)
- **Team lead:** `@ilhamfp` · **Platform:** [Pasal.id](https://pasal.id) (`228,681` indexed public regulations)
- **Branch:** `pasal-meta-crossref` (`base_commit: b9da225f323f6deb8153d9db6b7fc401abca8b73`, Halo 1.3.1)
- **Released Adapter (548.54 MB exact stacked `r=48` PEFT, Apache-2.0):** `ilhamfp/Pasal-CrossRef-Muse-Glimmer-30B`
- **Interactive Demo & 487-Law Explorer:** `https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Muse`
- **Datasets:** [Training (`<=2024`, 0% Meta teachers)](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID) · [Unseen 2026 Test Suite](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026)
- **Full Technical Report:** [WRITEUP.md](pasal_crossref/WRITEUP.md)

---

## The Story in Plain English

We run **[Pasal.id](https://pasal.id)**, an Indonesian legal platform indexing **228,681 public regulations**. Every Indonesian statute constantly cites, amends, or repeals other statutes—forming a live dependency graph that citizens, lawyers, and businesses rely on to verify whether a legal rule is still in force.

![Why linking Indonesia's 228,681 laws breaks pattern-matching rules](pasal_crossref/assets/fig1_problem_pdf_web.png)

Pasal.id's legacy regex linker (`crossref.ts`) reaches only **21.86%** full-article exact match on unseen 2026 laws, emits **164.7 broken self-links per 1,000 articles** whenever an amending clause quotes an external statute, and detects **zero** amendment or repeal relationships.

![Regex pattern rules vs post-trained Muse-Glimmer-30B](pasal_crossref/assets/fig2_regex_vs_model.png)

Using **White Circle Halo 1.3.1** (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`) on a single H200 GPU, we post-trained **`meta-models/Muse-Glimmer-30B`** strictly on Indonesian laws enacted up to 2024 (**0% Meta models in our training data**) via Stage-1 SFT LoRA (`r=32`) + local NVMe streaming merge + Stage-2 1:1 Balanced DPO LoRA (`r=16`), then mathematically stacked both adapters into one portable **548.54 MB `r=48` PEFT adapter** (`109×` smaller than a 60 GB full merge, `max_delta = 0.0`).

![Post-trained Muse-Glimmer-30B sets a new high on unseen 2026 laws](pasal_crossref/assets/fig3_improvement_chart.png)

### Key Findings on 487 Unseen 2026 Articles (416 Disjoint Law Families, 3 Seeds)

- **Highest open-weight accuracy with zero broken self-links:** Reaches **89.32%** full-article grounded exact match on `test_gold` (`n=334`; **91.62%** SemEM, **92.91%** TgtEM, **94.54%** grounded F1, **97.12%** RepEM, **83.76%** HardEM, **90.03%** Firecrawl-verified test slice), **89.52%** on `reserve_gold` (`n=105`, **95.16%** F1), **88.19%** EM / **93.75%** SemEM on live Firecrawl BPK PDFs (`n=48`), and **89.25%** across all **487** unseen 2026 articles—with **0 broken self-links across all 1,461 pooled 2026 predictions**. Beats hand-tuned `upgraded_regex_v3` by **+16.87 pp** (`p<1e-5`) and sibling `Pasal-CrossRef-Qwen3-4B` by **+4.09 pp** (`[+1.09, +7.25]`, `p=0.0048`).
- **Why Stage-2 Balanced DPO was decisive on Muse-30B:** Untouched `Muse-Glimmer-30B` is already strong zero-shot (**86.93%** test EM), but it emits internal `to=self` reasoning traces on `1,761/1,761` prompts—burning **1.22M** output tokens and truncating **90** dense Indonesian statutes (**93.7%** RawJSON, **86.03%** F1). Stage-1 SFT alone eliminates all truncations (`+6.09 pp` F1 → **92.12%**) while dipping `-1.30 pp` on GrndEM (**85.63%**). Stage-2 1:1 Balanced DPO rescues and lifts every metric: **+3.69 pp** over SFT on `test_gold` (`[+1.62, +5.99]`, `p=0.0004`, `18W/2L`), **+2.81 pp** over SFT on `combined_487` (`[+1.05, +4.62]`, `p=0.0002`), and **+8.51 pp** grounded F1 over untouched base (**86.03% → 94.54%**).
- **2.0× faster, 3.1× fewer tokens, and +49% more clickable Pasal.id links:** On Pasal.id's live **228,681-work** catalog replay, post-trained Muse-30B eliminates all 90 truncations, runs **1.99× faster** (`3,795s → 1,908s`, cutting GPU cost from **$3.25 → $1.63/1k** raw / **$1.51/1k** hybrid), extracts **2,742.5** target-valid links/1k (`+512` over base; `2.6×` web regex), raises clickable catalog-resolved links **+49%** over untouched base (`709.6 → 1,056.9/1k`), unlocks **266.5** operative amend/repeal links/1k (vs `0` web regex), and cuts unsafe links **-91.9%** (`847.3 → 68.9/1k`) with **0.0** false self-links/1k.

![Honest Pasal.id production replay on 228,681 works](pasal_crossref/assets/fig4_production_impact.png)

![End-to-end Halo 1.3.1 post-training pipeline for Muse-Glimmer-30B](pasal_crossref/assets/fig5_halo_pipeline.png)

---

## Verified Benchmark Summary (487 Unseen 2026 Articles / 416 Disjoint Families)

| System | Test EM (`n=334`) | Test SemEM | Test F1 | RepEM | HardEM | Reserve (`n=105`) | Live PDF (`n=48`) | Combined 487 | FSelf (487) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pasal.id old batch regex (`extract_citations.py`) | 16.17% | 16.17% | 0.88% | 27.34% | 8.21% | 13.33% | 37.50% | 17.66% | 0 |
| Pasal.id current web regex (`crossref.ts`) | 21.86% | 21.86% | 13.17% | 35.25% | 12.31% | 20.00% | 41.67% | 23.41% | 91 |
| Hand-tuned `upgraded_regex_v3` | 72.46% | 72.46% | 84.96% | 89.93% | 60.00% | 74.29% | 79.17% | 73.51% | 0 |
| `Pasal-CrossRef-Qwen3-4B` (V3 ref, 3s) | 85.23% | 88.52% | 92.06% | 96.88% | 76.92% | 92.38% | 85.42% | 86.79% | 0 |
| Halo 1.3.1 Stage-1 SFT (`r=32`, 3s) | 85.63% | 90.82% | 92.12% | 95.68% | 78.46% | 87.62% | 89.58% | 86.45% | 0 |
| Untouched `Muse-Glimmer-30B` (matched, 3s) | 86.93% | 89.62% | 86.03% | 93.77% | 82.05% | 85.40% | 90.28% | 86.93% | 0 |
| **Pasal-CrossRef-Muse-Glimmer-30B (Ours, `r=48`, 3s)** | **89.32%** | **91.62%** | **94.54%** | **97.12%** | **83.76%** | **89.52%** | **88.19%** *(93.75% Sem)* | **89.25%** | **0** |

## How to reproduce

```bash
# Single-command SHA-256 verified reproduction on 1x H200 inside public.ecr.aws/whitecircle/halo:hopper-1.3.1 (~33 min)
# Works on both unmodified base_commit (evaluates untouched meta-models/Muse-Glimmer-30B) and this branch (evaluates stacked r=48 adapter):
bash -c 'curl -fsSL https://huggingface.co/spaces/ilhamfp/PasalCrossRef-Muse/resolve/3a139a3d163ece591737023c714c51502f1ce181/reproduce.pyz -o /tmp/pasal_meta_reproduce.pyz && echo "23aace87146d07177cba74d24dad5a825a779e10e3631403ef882236cec44c2c  /tmp/pasal_meta_reproduce.pyz" | sha256sum -c - && python3 /tmp/pasal_meta_reproduce.pyz'

# Or run full Halo 1.3.1 SFT + NVMe merge + Balanced DPO + exact r=48 stacking (~142 min) and 3-seed eval directly from this branch:
bash competition/pasal_crossref/train.sh
bash competition/pasal_crossref/evaluate.sh
MODEL_ID=meta-models/Muse-Glimmer-30B bash competition/pasal_crossref/evaluate.sh
```

- **Pinned `reproduce.pyz` SHA-256:** `23aace87146d07177cba74d24dad5a825a779e10e3631403ef882236cec44c2c`
- **Hardware & Container:** `1× H200` (141 GiB), `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (`~33 min` for 3-seed tuned eval; `~142 min` for full SFT+DPO training).

## What it builds on

- White Circle Halo 1.3.1 (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`): https://github.com/whitecircle/halo
- Base model (Apache-2.0): https://huggingface.co/meta-models/Muse-Glimmer-30B (pinned revision `1297fd7dfeac4598948a5d15886968435c81c2b7`)
- Frozen SHA-256-verified datasets: https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID and https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026
- Open-weight consensus teacher models (`<=2024` training data only, 0% Meta): `mistralai/Mistral-Small-3.2-24B-Instruct-2506`, `google/gemma-4-26b-a4b-it`, `openai/gpt-oss-20b`.

## Limits

- **Modest exact-match CI over a very strong zero-shot reasoning baseline:** Because untouched `Muse-Glimmer-30B` already reaches `86.93%` `test_gold` EM via verbose `to=self` chain-of-thought, our paired 95% law-family cluster CI for `GrndEM` spans zero slightly (`+2.40 pp [-0.41, +5.10]`, one-sided `p=0.0490` on test; `+2.33 pp [-0.27, +4.73]`, `p=0.0360` on combined 487), whereas gains on `TgtEM` (`+3.35 pp [+0.91, +5.78]`, `p=0.0038`), `SemEM` (`+2.53 pp [+0.07, +4.92]`, `p=0.0220`), `GrndF1` (`+8.51 pp` test / `+8.57 pp` combined), Stage-2 DPO over SFT (`+3.69 pp [+1.62, +5.99]`, `p=0.0004`), truncation elimination (`90 → 0`), and `2.0×` serving speedup are decisive.
- **Live Firecrawl PDF quote-gate misses (`n=48`):** On `firecrawl_live_2026`, `tuned` improves `SemEM` and `TgtEM` (`90.28% → 93.75%`, `+3.47 pp`) but dips `-2.08 pp` on strict `GrndEM` (`90.28% → 88.19%`, `3W/41T/4L`) due to 2 `uud_not_in_evidence` quote-shortening trims and 1 malformed JSON (`99.3%` RawJSON)—all safely intercepted by deterministic quote verification.
- **General control reasoning-compression tradeoff:** Training `Muse-Glimmer-30B` to emit direct JSON suppresses `to=self` reasoning traces (`1,761 → 0` reasoned prompts at `reasoning_effort=low`). While `general/tools` improves (`96.67% → 100.00%`) and `fresh/tools` / `general/knowledge` hold at `100.00%`, zero-CoT `general/instructions` (`96.67% → 88.33%`) and `general/math` (`96.67% / 100.00% → 75.00% / 83.33%`) decline. Because our release is a portable `548.54 MB` LoRA adapter, Pasal.id attaches it strictly for legal cross-reference batching and detaches it for general reasoning.
- **Label provenance & serving backend:** Held-out 2026 gold labels combine 3-family open-weight consensus with deterministic-gate blinded adjudication; independent Indonesian lawyer inter-annotator agreement remains future work. Batch serving economics (`$1.63/1k` raw, `$1.51/1k` hybrid) reflect HF Transformers BF16 `batch_size=40` on 1× H200 (`$4.50/hr`); vLLM continuous batching would further lower cost.

## Acknowledgment

- Rules read and accepted by: `@ilhamfp`, 2026-12-14
