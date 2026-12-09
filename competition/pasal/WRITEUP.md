# When should Gemma withhold a judgment?

**Best Gemma Post-training · Best Use of Modal**

Team lead: @ilhamfp

A party’s filing can tell us what its lawyer argued. To tell whether the judges agreed, we need their reasons or order. PasalBench gives the model a claim and numbered excerpts from an Indonesian Supreme Court or Constitutional Court decision. A correct response gives the verdict and the smallest sufficient set of passage numbers. When the excerpts leave the issue open, the correct response is an empty evidence list and the label `tidak_cukup`.

## What the adapter learned

On 30 fresh July-onward judgments, the untouched Gemma 4 E4B instruction model answered 156/180 prompts correctly with exact citations. Pasal v2 answered **167/180**. The improvement was **6.11 percentage points**, with a paired judgment-bootstrap 95% interval of **+1.11 to +12.78**. Each judgment contributed two views at three decoding seeds. Thirty judgments determine how widely we can generalize.

| Test | Base | Pasal v2 |
|---|---:|---:|
| Fresh primary, matched Modal H100 | 156/180 | 167/180 |
| Same primary prompts, independent Hugging Face H200 replay | 155/180 | 167/180 |
| Fresh raw JSON tool requests, Modal H100 | 60/60 | 60/60 |
| Later transfer set, 59 judgments, cited answers | 328/354 | 313/354 |
| Later party-filing vs judicial-reasoning test, complete pairs | 2/8 | 4/8 |

We trained a rank-16 Halo LoRA adapter on 1,522 legal conversations and 192 synthetic tool requests. The earlier legal-only adapter answered 54/60 fresh tool requests correctly. Mixing tool examples back into training restored 60/60 while preserving most of the primary legal gain. The data release includes the training conversations and code for assembling them. [Model and files](https://huggingface.co/ilhamfp/Pasal-Gemma-4-E4B-Evidence-v2) · [Training release](https://huggingface.co/datasets/ilhamfp/Pasal-Evidence-Tool-Training-ID) · [Fresh evaluation](https://huggingface.co/datasets/ilhamfp/PasalBench-Evidence-ID-Fresh)

## Two decisions behind the averages

In Supreme Court case **1443 PK/PDT/2025**, base treated a party’s filing as evidence that the judges agreed. V2 correctly withheld that inference. In the eight-case study, both checkpoints answered all eight questions correctly once they had the judges’ own reasoning. The difference came from how they read the filings alone. Two pairs changed in v2’s favor. The small-sample two-sided sign test gives *p* = 0.50.

An appellate example shows what v2 gave up. One excerpt said the Bandung High Court had affirmed the Bogor District Court. Another said the district court had granted the plaintiff’s claim in full. Together they contradicted the assertion that the appeal ended in rejection. Base returned `dibantah` and cited passages 1 and 2. V2 returned `tidak_cukup` with no citations. In the separate 59-judgment transfer study, 25 correct, cited base answers became v2 abstentions. That tradeoff matters for readers who already have sufficient evidence. [Supreme Court source for the appellate example](https://putusan3.mahkamahagung.go.id/direktori/download_file/11f0f73a665fcd98a27d303933313034/pdf/11f0f73a665e3ed897be303933313034)

## Platforms used

Modal H100 jobs ran source-based question authoring, blind reading, Halo training and matched inference. We froze the prompts before the comparison, retained each raw response and verified the saved adapter in a clean retrain from public inputs. The retrained weights matched the released adapter byte for byte. Modal showed **$27.99** in cumulative project usage at the historical Gemma readback. That figure covers multiple jobs. An independent Hugging Face Jobs H200 replay downloaded public releases anonymously and reproduced the tuned primary score. The H200 replay and its retries consumed **$2.75** in prepaid credit. Qwen and Mistral assisted with data authoring. Codex and Gemini assisted with editing and review.

## Reproduction and scope

Run the following from the Gemma entry branch in the pinned Halo environment. Both commands use the same prompt bank, exact-citation scorer and decoding settings. The case reader on the existing Space lets a reader inspect a question and its evidence. [Interactive case reader](https://huggingface.co/spaces/ilhamfp/PasalBench)

```sh
bash competition/pasal/evaluate.sh google/gemma-4-E4B-it 42 43 44
bash competition/pasal/evaluate.sh ilhamfp/Pasal-Gemma-4-E4B-Evidence-v2 42 43 44
```

The model reads passages supplied by the caller. The smaller primary sample missed the original 100-family target. AI reviewers checked the labels and references against the source records. Independent human legal review remains outstanding. [White Circle Halo](https://github.com/whitecircle/halo) · [Gemma base](https://huggingface.co/google/gemma-4-E4B-it)
