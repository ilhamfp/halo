# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Category (optimization tracks): n/a (post-training track)
- Reference row (optimization tracks): n/a (post-training track)
- Best-use tracks: none (`partner_tracks: []`)
- Team lead: `@ilhamfp`
- Branch of the public fork that holds the final code: `pasal-gpt-oss-crossref`
- Links: [Track Space & 487-Law Explorer](https://huggingface.co/spaces/ilhamfp/PasalCrossRef-gpt-oss) · [Flagship 6-Model Explorer](https://huggingface.co/spaces/ilhamfp/PasalCrossRef) · [Live Demo (`pasal.id/rujukan-ai`)](https://pasal.id/rujukan-ai) · [Released Adapter (`45.59 MB`)](https://huggingface.co/ilhamfp/Pasal-CrossRef-gpt-oss-20b) · [X Post](https://x.com/ilhamfputra/status/2132339178637811716) · [Full Technical Writeup](pasal_crossref/WRITEUP.md)

## What changed and why

Indonesian statutory law is a dense cross-reference graph where amendments quote older clauses verbatim and closing provisions repeal prior regulations. On **[Pasal.id](https://pasal.id)** — a live production Indonesian legal platform serving **tens of thousands of daily visitors** across **226,798 public regulations** — legacy regex mis-links quoted clauses back to themselves (`164.7` broken self-links/1k), while untouched `openai/gpt-oss-20b` burns long Harmony reasoning traces (`48.8024%` strict full-article EM, `39.6583%` F1, `64.1717%` valid JSON, `9.16 art/s`). Using White Circle Halo 1.3.1 (`hopper-1.3.1`), we engineered a clean **Path A** post-training recipe for `openai/gpt-oss-20b` (via BF16 training mirror `unsloth/gpt-oss-20b-BF16` rev `cc89b3e7fd423253264883a80a4fa5abc619649f`) on frozen `<=2024` statutes (`5,455` SFT rows → local NVMe merge → `690` zero-skew Balanced DPO pairs) that exports an exact stacked **`45.59 MB`** `r=48` attention-only LoRA adapter (`9.313e-10` FP32 delta parity, **`0.00000` attention-sink drift**) verified directly on official `openai/gpt-oss-20b` via stock `PeftModel` and native vLLM LoRA.

- **Smallest adapter & lowest serving cost of all 6 PasalCrossRef tracks:** `45.59 MB` stacked `r=48` adapter runs natively on official `openai/gpt-oss-20b` at **`23.28 art/s`** and **`$0.0537 / 1k`** (`2.54×` faster, `4.38×` fewer output tokens than base), cutting broken self-links **98.2%** (`164.7 → 3.0 / 1k`) on honest 226,798-work Pasal.id replay.
- **Clean Harmony + Live-Sink Path A (`reset_sinks: false`):** Enforces `attn_implementation: eager`, `packing: false`, and bundles `gpt-oss-harmony.jinja` so training, `PeftModel`, and native vLLM LoRA share byte-identical prompts with `0.00000` sink drift.
- **Two reusable Halo 1.3.1 `gpt-oss` recipe discoveries:** (1) `max_length: 4096` is required on schema-heavy prompts (`max_length: 2048` silently drops `93.1%` of SFT and `100%` of DPO rows; `4096` retains `98.7%` SFT / `100%` DPO cleanly on 1× H200); (2) Hub's default `router_aux_loss_coef: 0.9` must be overridden to `0.001` so MoE auxiliary loss does not overwhelm small-batch SFT/DPO token loss.

## Result

Headline metric: **strict grounded full-article exact match** on unseen 2026 `test_gold` (`n=334`, 301 disjoint families): **`48.8024%` → `84.0319%`** (`+35.23 pp`, 95% law-family cluster bootstrap CI `[+30.64, +39.78] pp`). Measured in one matched 3-seed job (`seeds 42/43/44`, `temp=0.2, top_p=0.95, top_k=64`, `max_new_tokens=2048` legal / `512` controls, byte-identical Harmony prompts) on **1× H200** via `vllm-0.32.0-1.3.1` directly on official `openai/gpt-oss-20b`:

- `test_gold` (`n=334`, 301 fam): strict grounded EM `48.8024%` → **`84.0319%`** · semantic EM `49.4012%` → `86.5269%` · target EM `54.3912%` → `87.8244%` · grounded micro-F1 `39.6583%` → **`90.4918%`** (`+50.83 pp`) · raw JSON valid `64.1717%` → `99.8004%`
- `test_gold` slices: representative (`n=139`) `70.9832%` → `94.4844%` · hard (`n=195`) `32.9915%` → **`76.5812%`** · Firecrawl live-verified (`n=204`) `51.9608%` → `85.6209%`
- `reserve_gold` (`n=105`, 99 fam): `45.3968%` → **`86.6667%`** EM (`34.0426%` → `89.1663%` F1)
- `firecrawl_live_2026` (`n=48`, 16 fresh BPK PDFs): `56.9444%` → **`85.4167%`** EM (`40.4167%` → `91.1765%` F1)
- `combined_487` (`n=487`, 416 fam): `48.8706%` → **`84.7365%`** EM (`38.4167%` → `90.2410%` F1)
- Pasal.id 226,798-work catalog replay (per 1k articles): target-valid `796.4100` → **`2649.7000`** · clickable resolved `74.8500` → **`1056.8900`** · valid operative `65.8700` → **`251.5000`** · throughput `9.1600` → **`23.2800 art/s`** · serving cost `$0.1365` → **`$0.0537 / 1k`**
- General controls (3 seeds, regressions disclosed): `general/tools` `0.0000%` → `85.0000%` · `fresh/tools` `0.0000%` → `60.0000%` (`+15.0 pp` from DPO) · `general/knowledge` `100.0000%` → `85.0000%` · `general/instructions` `98.3300%` → `61.6700%` · `general/math` `100.0000%` → `75.0000%`

## How to reproduce

```bash
curl -fsSL https://huggingface.co/spaces/ilhamfp/PasalCrossRef-gpt-oss/resolve/cece9741231e053d40dae184dfac6ba1d45fc64c/reproduce.pyz -o /tmp/pasal_reproduce.pyz && echo "70538a3603f80a4d9935a4df13b3442443ca161179c655432846b32a623294ac  /tmp/pasal_reproduce.pyz" | sha256sum -c - && python3 /tmp/pasal_reproduce.pyz
```

Requires **1× H200** GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (~9 min eval; automatically scores untouched `openai/gpt-oss-20b` on `base_commit` and `ilhamfp/Pasal-CrossRef-gpt-oss-20b` on `HEAD`). Full single-job training: `bash competition/pasal_crossref/train.sh`; full 3-seed eval: `bash competition/pasal_crossref/evaluate.sh`; deterministic scorer unit tests: `python3 -m unittest competition/pasal_crossref/test_scorer.py -v`.

## Platforms and compute

Disclosed transparently (`partner_tracks: []` on this branch): **Modal (1× H200)** ran all 5 Halo GPU jobs (`252.62 GPU min`, `~$26.90` est. total; full reproducible train + 2026 eval pipeline `200.44 GPU min`, `~$21.35`; see `competition/pasal_crossref/results/gptoss_compute_ledger.json`). **Hugging Face Hub** hosts the public `45.59 MB` adapter, frozen datasets, and interactive Spaces. **Firecrawl** verified `204` live 2026 regulation pages and scraped `48` live 2026 BPK PDFs for the shared frozen benchmark.

## What it builds on

- White Circle Halo (`hopper-1.3.1` / `vllm-0.32.0-1.3.1`): [https://github.com/whitecircle/halo](https://github.com/whitecircle/halo)
- Base model & BF16 mirror: [https://huggingface.co/openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b), [https://huggingface.co/unsloth/gpt-oss-20b-BF16](https://huggingface.co/unsloth/gpt-oss-20b-BF16)
- Frozen datasets: [https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID), [https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026)
- Open-weights `<=2024` consensus teachers: [mistralai/Mistral-Small-3.2-24B-Instruct-2506](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506), [google/gemma-4-26b-a4b-it](https://huggingface.co/google/gemma-4-26b-a4b-it), [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b)

## Limits

Specialized for Indonesian statutory cross-reference JSON extraction; trades off general-domain accuracy (`general/knowledge` `100.0000%` → `85.0000%`, `general/instructions` `98.3300%` → `61.6700%`, `general/math` `100.0000%` → `75.0000%`), while Balanced DPO recovered `+15.0 pp` on `fresh/tools` (`45.0%` → `60.0%`) and cut `test_gold` false self-links `73.9%` vs Stage-1 SFT (`23 → 6`). Base scored `0.0000%` on strict tool-JSON controls because Harmony routed tool calls to `<|channel|>commentary` rather than plain JSON in `<|channel|>final`. Remaining misses (`52/334` seed 42) concentrate in nested quoted amendment blocks (`hard:pasal_perubahan_quoted_ref` `43.33%`) and long preambles (`hard:mengingat` `54.39%`). Always deploy behind deterministic evidence verification and catalog resolution.

## Acknowledgment

- Rules read and accepted by: `@ilhamfp`, 2026-12-14
