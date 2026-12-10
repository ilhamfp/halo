# Can Muse finish a cited answer within the same token budget?

**Best Muse Post-training**

Team lead: @ilhamfp

A reader asked whether Indonesia’s Supreme Court denied a cassation petition. The relevant order was in passage 3. At the original development seed, untouched Muse exhausted its 512-token budget. The adapter returned `{"label":"didukung","evidence":["3"]}`. Both saw the same excerpts and had the same budget. [Supreme Court source](https://putusan3.mahkamahagung.go.id/direktori/download_file/11f0fdab64d019168f25313431353032/pdf/11f0fdab64ce5ae0c022313431353032)

Each of 40 judgments, 20 per court, contributes four views. A complete pair requires both the correct verdict with minimal citations on a contradicted claim and a correct abstention when its proof is removed. Exact final-channel answers count. All models used the same user-visible answer parser and native generation limits within this comparison.

## Results across three decoding seeds

| Measure | Untouched Muse | Halo adapter |
|---|---:|---:|
| Complete evidence pairs | 99/120 | 102/120 |
| All four evidence views correct | 78/120 | 95/120 |
| Supported claims with exact citations | 96/120 | 111/120 |
| Abstained despite sufficient evidence (lower is better) | 0/360 | 48/360 |
| Outputs reaching the 512-token limit | 59/816 | 0/816 |
| Raw JSON tools | 93/96 | 96/96 |
| General controls | 228/240 | 197/240 |

Median generated tokens per prompt at seeds 42, 43 and 44 were **255.5, 261.5, 275** for base and **14, 14, 14** for the adapter, counting all 272 prompts at each seed. The cap, sampling settings and final-answer extraction were identical. These are response-length measurements. GPU throughput and serving latency under load were outside this experiment.

In an exploratory check restricted to the 100 pair observations where both models finished both answers, base solved 99 and the adapter solved 94. Of 8 pairs gained overall, 8 included a capped base response. The subset was defined by observed completion behavior and is descriptive.

The general-control loss and excess abstentions triggered the predeclared development hold. The checkpoint is best evaluated as a tradeoff between concise, machine-readable decisions and retained general performance.

The strict complete-pair difference was **+2.50 percentage points**, with a court-stratified judgment-bootstrap 95% interval of **-5.83 to +10.83**. Each judgment was resampled with all three seeds together.

## Method and platforms used

Halo trained one LoRA adapter on 256 conversations, including matched evidence-removal examples and 32 tool requests, for 32 optimizer updates on a Modal H200. The curriculum came from the pinned public Pasal training release. The 40 development judgments were separate from the training families and have four views each. Source passages and minimal proof sets were AI-reviewed. Each seed also included 32 tool and 80 general controls. The original seed-42 comparison was followed by two new runs on the same exposed development questions. The later seeds measure sampling variability on these judgments.

Modal provided the training and inference GPUs. The three-seed comparison used 1,632 native generations across base and adapter. Recorded per-request generation time sums to 3.37 H200-hours across both models, excluding model loading, training, and idle allocation. Both runs used BF16 eager decoding at batch one, temperature 0.2, top-p 0.95, top-k 64 and a 512-token generation ceiling. Gemini 4 Neon reviewed the original study design and seed-42 results. The extra seeds were checked by reconstructing raw native responses independently. [Base model](https://huggingface.co/meta-models/Muse-Glimmer-30B) · [Upstream training data](https://huggingface.co/datasets/ilhamfp/Pasal-Evidence-Tool-Training-ID) · [Halo](https://github.com/whitecircle/halo)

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
