# Can legal practice teach Ministral more than JSON formatting?

**Best Mistral Post-training**

Team lead: @ilhamfp

The untouched Ministral model enclosed all 960 legal answers in Markdown fences. A downstream service expecting a JSON object would reject every one. To isolate how much improvement came from following that output contract, we taught a second adapter to copy a supplied answer. It saw the same target strings, in the same order, as our legal-practice adapter. Only the legal-practice arm had to derive the answer from the excerpts.

## The comparison

We used 80 distinct Indonesian judgments, 40 per court. We asked about an explicit contradiction, removed its decisive passage, swapped an irrelevant passage, and tested a supported claim. A complete pair requires both a correctly cited contradiction and a correct abstention on its missing-proof version. Three decoding seeds yield 240 paired observations on those same 80 judgments. Codex and Gemini reviewed blinded, shown-only packets. No independent legal practitioner graded this set.

| Three-seed measure | Untouched base | Formatting practice | Legal practice |
|---|---:|---:|---:|
| Complete pairs, strict raw JSON | 0/240 | 124/240 | **165/240** |
| Complete pairs, one outer fence allowed on every arm | 134/240 | 124/240 | **165/240** |
| Supported claims with exact citations, one fence allowed | **223/240** | 222/240 | 211/240 |
| All four views correct, one fence allowed | 120/240 | 111/240 | **139/240** |
| Raw tool requests | 0/96 | **96/96** | 95/96 |
| General controls | 137/240 | **196/240** | 195/240 |

Legal practice gained **17.08 percentage points** over the matched formatting control on complete pairs (judgment-level 95% interval **+10.42 to +24.58**). Allowing one enclosing fence for every model put the gain over untouched base at **12.92 points** (95% interval **+6.67 to +20.00**). The two adapters used different donor families. The comparison estimates the effect of these two complete recipes.

The support loss exceeded our predeclared two-point tolerance. A rule using word overlap alone also completed 61/80 pairs while failing every supported claim. We therefore report all four views, and held the adapter out of confirmation. These results establish an improvement on this development task. Claims about general legal competence need a harder independent test.

## Method and platforms used

We fitted two rank-16 adapters on the same BF16 Ministral revision with Halo. Each used 72 conversations from 32 donor families, evenly split by court, with nine optimizer steps and exactly 1,158 supervised native tokens. Training sources were disjoint between arms and from the 80 evaluation judgments. Both fits and all 3,888 evaluation generations ran on Modal H200s. The recorded upper bound for the completed fitting and evaluation jobs was **$9.44**. Gemini 4 Neon reviewed benchmark sufficiency before fitting and the result after scoring. The original tokenizer configuration and warning are documented with the recipe. [Ministral base](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16) · [Upstream training release](https://huggingface.co/datasets/ilhamfp/Pasal-Evidence-Tool-Training-ID) · [Halo](https://github.com/whitecircle/halo)

## Reproduce the comparison

In a checkout of this track’s branch, set `DATA` to a local copy of the public dataset. The CPU replay verifies the released input and response fingerprints before scoring. To generate new responses, set `ADAPTER` to the matching adapter directory and use the pinned Halo image on one H200. The fitted checkpoint is a PEFT adapter over the exact base revision in `competition/pasal-release/release.json`.

```sh
python competition/pasal-release/run_entry.py score base --data "$DATA"
python competition/pasal-release/run_entry.py score tuned --data "$DATA"
python competition/pasal-release/run_entry.py generate base --data "$DATA"
python competition/pasal-release/run_entry.py generate "$ADAPTER" --data "$DATA"
python competition/pasal-release/run_entry.py fit tuned --data "$DATA"
```

Use `score format` for the matched control and `fit format` to retrain it.

See the evidence directory on the track branch for the base revision, checkpoint and prompt hashes, per-seed scores and archived generation receipts.
