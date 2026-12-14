# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Category (optimization tracks): n/a (post-training track)
- Reference row (optimization tracks): n/a (post-training track)
- Best-use tracks: none
- Team lead: `@ilhamfp`
- Branch of the public fork that holds the final code: `pasal-gpt-oss-crossref`

## What changed and why

Indonesian statutes constantly cite, amend, and repeal other regulations; on Pasal.id's 226,798-law index, regex mis-links quoted amendment clauses back to themselves, while untouched `openai/gpt-oss-20b` spends long Harmony reasoning traces and truncates dense articles (`48.8024%` strict full-article exact match, `39.6583%` micro-F1). Using White Circle Halo 1.3.1 (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`), we post-trained `openai/gpt-oss-20b` (via BF16 training mirror `unsloth/gpt-oss-20b-BF16` rev `cc89b3e7fd423253264883a80a4fa5abc619649f`) under **Path A**: preserving live pretrained attention sinks (`reset_sinks: false`, `attn_implementation: eager`, `packing: false`), overriding Hub's `router_aux_loss_coef: 0.9` to `0.001`, expanding `max_length` to `4096` (retaining 98.7% of SFT and 100% of DPO prompts), and bundling `gpt-oss-harmony.jinja`. A single unbroken 1× H200 run performs Stage-1 SFT (`r=32`, 5,455 `<=2024` rows) → local NVMe merge (`0.00000` attention-sink drift) → Stage-2 Balanced DPO (`r=16`, 690 zero-skew pairs) → exact stacked `r=48` attention LoRA export (`45.59 MB`, FP32 delta diff `9.313e-10`) that loads directly onto official `openai/gpt-oss-20b` via stock `PeftModel` and native vLLM LoRA.

Full interactive writeup & 487-law explorer: [https://huggingface.co/spaces/ilhamfp/PasalCrossRef-gpt-oss](https://huggingface.co/spaces/ilhamfp/PasalCrossRef-gpt-oss) (detailed technical report in [`competition/pasal_crossref/WRITEUP.md`](pasal_crossref/WRITEUP.md)).

## Result

Headline metric: **strict grounded full-article exact match** on unseen 2026 `test_gold` (`n=334`, 301 disjoint families): **`48.8024%` → `84.0319%`** (`+35.23 pp`, 95% law-family cluster bootstrap CI `[+30.64, +39.78] pp`). Measured in one matched 3-seed job (seeds `42/43/44`, `temp=0.2, top_p=0.95, top_k=64`, `max_new_tokens=2048` legal / `512` controls, byte-identical Harmony prompts) on 1× H200 via `vllm-0.32.0-1.3.1` directly on `openai/gpt-oss-20b`:

- `test_gold` (`n=334`, 301 fam) strict grounded EM: `48.8024%` → **`84.0319%`** (semantic EM `49.4012%` → `86.5269%`, target EM `54.3912%` → `87.8244%`, grounded micro-F1 `39.6583%` → **`90.4918%`**, raw JSON valid `64.1717%` → `99.8004%`)
- `test_gold` slices: representative (`n=139`) `70.9832%` → `94.4844%`; hard (`n=195`) `32.9915%` → `76.5812%`; Firecrawl live-verified (`n=204`) `51.9608%` → `85.6209%`
- `reserve_gold` (`n=105`, 99 fam): `45.3968%` → **`86.6667%`** EM (`34.0426%` → `89.1663%` F1)
- `firecrawl_live_2026` (`n=48`, 16 works): `56.9444%` → **`85.4167%`** EM (`40.4167%` → `91.1765%` F1)
- `combined_487` (`n=487`, 416 fam): `48.8706%` → **`84.7365%`** EM (`38.4167%` → `90.2410%` F1)
- Honest Pasal.id 226,798-work catalog replay (per 1k articles): target-valid `796.4100` → **`2649.7000`**, clickable resolved `74.8500` → **`1056.8900`**, valid operative `65.8700` → **`251.5000`**, throughput `9.1600` → **`23.2800 art/s`** (2.54× faster, 4.38× fewer output tokens), cost `$0.1365` → **`$0.0537 / 1k`**
- General controls (3 seeds, including regressions): `general/tools` `0.0000%` → `85.0000%`, `fresh/tools` `0.0000%` → `60.0000%`, `general/knowledge` `100.0000%` → `85.0000%`, `general/instructions` `98.3300%` → `61.6700%`, `general/math` `100.0000%` → `75.0000%`

## How to reproduce

```bash
curl -fsSL https://huggingface.co/spaces/ilhamfp/PasalCrossRef-gpt-oss/resolve/cece9741231e053d40dae184dfac6ba1d45fc64c/reproduce.pyz -o /tmp/pasal_reproduce.pyz && echo "70538a3603f80a4d9935a4df13b3442443ca161179c655432846b32a623294ac  /tmp/pasal_reproduce.pyz" | sha256sum -c - && python3 /tmp/pasal_reproduce.pyz
```

Requires **1× H200** GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.1` (~9 minutes for evaluation; full training via `bash competition/pasal_crossref/train.sh` and full evaluation via `bash competition/pasal_crossref/evaluate.sh`). Automatically evaluates untouched `openai/gpt-oss-20b` on `base_commit` and `ilhamfp/Pasal-CrossRef-gpt-oss-20b` on `HEAD`.

## What it builds on

- White Circle Halo: [https://github.com/whitecircle/halo](https://github.com/whitecircle/halo)
- Base model & BF16 training mirror: [https://huggingface.co/openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b), [https://huggingface.co/unsloth/gpt-oss-20b-BF16](https://huggingface.co/unsloth/gpt-oss-20b-BF16)
- Frozen datasets: [https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Train-ID), [https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026](https://huggingface.co/datasets/ilhamfp/PasalCrossRef-Bench-2026)
- Open-weights teacher pool (`<=2024` training consensus): [https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506), [https://huggingface.co/google/gemma-4-26b-a4b-it](https://huggingface.co/google/gemma-4-26b-a4b-it), [https://huggingface.co/openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b)

## Limits

Specialized for Indonesian statutory cross-reference JSON extraction; trades off some general-purpose accuracy (`general/knowledge` `100.0000%` → `85.0000%`, `general/instructions` `98.3300%` → `61.6700%`, `general/math` `100.0000%` → `75.0000%`), while untouched base scored `0.0000%` on strict tool-JSON controls because Harmony routed answers into `<|channel|>commentary` rather than plain JSON in `<|channel|>final`. Remaining misses (`52/334` on seed 42) concentrate in dense nested quoted amendment blocks (`hard:pasal_perubahan_quoted_ref` `43.33%`) and long preambles (`hard:mengingat` `54.39%`). Production deployment must retain deterministic verbatim-evidence verification and catalog resolution.

## Acknowledgment

- Rules read and accepted by: `@ilhamfp`, 2026-12-14
