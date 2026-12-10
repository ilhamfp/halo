# What did gpt-oss learn from Indonesian court evidence?

**Best gpt-oss Post-training**

Team lead: @ilhamfp

A JSON field can be meaningful to a reader and still be unusable by software. On a case about an administrative decision, the untouched model correctly selected passage 3. It wrote `bantah` for the verdict. The benchmark accepts `dibantah` (“contradicted”). The adapter returned that exact label with the same passage. We measured how much of the apparent gain survives treating those two spellings alike. [Supreme Court source](https://putusan3.mahkamahagung.go.id/direktori/download_file/11f0fddfcbdf88749a8d323033303038/zip/11f0fddfcbdcadfcb4c1323033303038)

## Results

The strict score required a correctly cited contradiction and an abstention after the decisive proof was removed. At three seeds, the base completed **0/120** pairs and the adapter completed **81/120**. The 120 observations came from 40 distinct judgments, 20 per court. Both models recognized all 120 missing-proof views.

| Same prompts and seeds | Untouched base | Halo adapter |
|---|---:|---:|
| Complete pairs, exact output contract | 0/120 | 81/120 |
| Complete pairs, also accept `bantah` for `dibantah` | 70/120 | 81/120 |
| All four evidence views correct, exact contract | 0/120 | 75/120 |
| Supported claims with exact citations | 106/120 | 104/120 |
| Abstained with decisive evidence present (lower is better) | 99/360 | 89/360 |
| Raw JSON tool requests | 7/96 | 96/96 |
| General controls | 118/240 | 162/240 |

The spelling diagnostic was added **after inspecting the outputs**. It changes that single verdict value symmetrically and preserves the original completion, schema and exact citation requirements. It reduces the complete-pair difference from 81 answers to 11. The model solved 24/60 strict pair observations in the Supreme Court and 57/60 in the Constitutional Court. These results support a claim about reliable structured output more strongly than broad gains in legal reasoning. The frequency of unwarranted abstention exceeded our 5% development ceiling. Confirmation remained reserved.

The single-label diagnostic complete-pair difference was **+9.17 percentage points**, with a court-stratified judgment-bootstrap 95% interval of **+1.67 to +17.50**. Each judgment was resampled with all three seeds together.

The strict complete-pair difference was **+67.50 percentage points**, with a court-stratified judgment-bootstrap 95% interval of **+55.00 to +80.00**. Each judgment was resampled with all three seeds together.

## Method and platforms used

Halo trained one LoRA adapter on 256 conversations, including matched evidence-removal examples and 32 tool requests, for 32 optimizer updates on a Modal H200. The curriculum came from the pinned public Pasal training release. The 40 development judgments were separate from the training families and have four views each. Source passages and minimal proof sets were AI-reviewed. Each seed also included 32 tool and 80 general controls. The original seed-42 comparison was followed by two new runs on the same exposed development questions. The later seeds measure sampling variability on these judgments.

Modal provided the training and inference GPUs. The three-seed comparison used 1,632 native generations across base and adapter. Recorded per-request generation time sums to 0.16 H200-hours across both models, excluding model loading, training, and idle allocation. Both runs used BF16 eager decoding at batch one, temperature 0.2, top-p 0.95, top-k 64 and a 512-token generation ceiling. Gemini 4 Neon reviewed the original study design and seed-42 results. The extra seeds were checked by reconstructing raw native responses independently. [Base model](https://huggingface.co/openai/gpt-oss-20b) · [Upstream training data](https://huggingface.co/datasets/ilhamfp/Pasal-Evidence-Tool-Training-ID) · [Halo](https://github.com/whitecircle/halo)

## Reproduce the comparison

In a checkout of this track’s branch, set `DATA` to a local copy of the public dataset. The CPU replay verifies the released input and response fingerprints before scoring. To generate new responses, set `ADAPTER` to the matching adapter directory and use the pinned Halo image on one H200. The fitted checkpoint is a PEFT adapter over the exact base revision in `competition/pasal-release/release.json`.

```sh
python competition/pasal-release/run_entry.py score base --data "$DATA"
python competition/pasal-release/run_entry.py score tuned --data "$DATA"
python competition/pasal-release/run_entry.py generate base --data "$DATA"
python competition/pasal-release/run_entry.py generate "$ADAPTER" --data "$DATA"
python competition/pasal-release/run_entry.py fit tuned --data "$DATA"
```

See the evidence directory on the track branch for the base revision, checkpoint and prompt hashes, per-seed scores and archived generation receipts.

## Does the gain survive a matched formatting control?

On 20 additional judgments, we asked about a case-specific finding and its opposite, first with the court’s decisive passage and again with a same-topic passage in its place. A pass required four correct verdicts with exact citations. The control learned to format supplied answers. Both adapters had the same 4,905 supervised token IDs and 32 updates.

Across three decoding seeds the legal adapter passed 23/60 judgment-seed observations, the matched control 15/60 and base 11/60. On ten Constitutional Court decisions the counts were 16/30, 6/30 and 2/30. On ten Supreme Court decisions they were 7/30, 9/30 and 9/30. The legal advantage over base was 20.0 percentage points (paired 95% interval +5.0 to +35.0). Its advantage over formatting was 13.3 points (0.0 to +26.7). Independent AI readers reviewed all four views. Repeated seeds are observations of the same judgment.

We also kept the registered procedural test. A rule using order headings and disposition words solved every one of its 32 judgments, and zero of the 20 case-specific reasoning judgments. Fourteen judgments appeared in both panels. This is why the procedural panel carries little evidence about legal reasoning.

[Matched-control public data and replay](https://huggingface.co/datasets/ilhamfp/PasalBench-gpt-oss-20b-Dev/tree/main/matched-control)

## Fresh replication on judicial rejections

We froze another 16 judgments, eight from each court, before running the same three models. Each judgment supplied a claim and its opposite, with and without decisive evidence. Correct verdicts and minimal citations on all four questions earned one pass per decoding seed.

Base passed 15/48, the formatting control 14/48 and the legal adapter 23/48. On Supreme Court judgments the counts were 9/24, 10/24 and 10/24. On Constitutional Court judgments they were 6/24, 4/24 and 13/24. Legal training gained 18.75 percentage points over matched formatting overall (paired 95% interval −2.08 to +39.58). The Constitutional Court gain was 37.50 points (+8.33 to +66.67). The Supreme Court difference was zero (−33.33 to +29.17). The registered cross-court criterion was missed.

The legal adapter correctly cited 31/48 contradicted claims versus 14/48 for formatting, while its supported-claim score fell from the formatting control’s 48/48 to 39/48. In 13 of the 16 judgments, the decisive excerpt was longer than the passage that replaced it.

This second sample repeats the court-specific pattern. It gives us a reason to investigate how the two courts express their findings. All 576 original responses were checked against their generated token IDs. The public replay scores every final answer. In 28 of 64 displayed prompts we removed identifying details from seven civil judgments. Those displays retain original token hashes and page references. Confirmation stayed sealed.

[Development scorecard](https://huggingface.co/datasets/ilhamfp/PasalBench-gpt-oss-20b-Dev/tree/main/rejection-replication).
