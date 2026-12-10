# PasalBench Evidence ID

**Best Gemma Post-training and Best Use of Modal** · Team lead: @ilhamfp

Public submission branch: `pasal-evidence-final-2026`. Base: `google/gemma-4-E4B-it`.

A rank-16 Halo adapter learns to cite the excerpts that resolve an Indonesian legal claim and abstain when the proof is missing. Mixing 192 tool conversations into the 1,522 legal training examples restored raw tool calls to 60/60 from 54/60 with the legal-only adapter.

On 30 fresh July-onward judgments, strict grounded accuracy rose from **156/180 to 167/180** on a Modal H100, a gain of 6.11 points (paired 95% interval +1.11 to +12.78). An independent Hugging Face H200 replay reproduced 167/180 for v2, against 155/180 for base. Each judgment contributed two questions and three seeds. In the later 59-judgment transfer study, base scored 328/354 and v2 scored 313/354. V2 sometimes withholds an answer when the excerpts support a decision.

Modal ran authoring, blinded reading, Halo training, retraining and matched evaluation. The full study includes the funding readback, exact-citation rule, supplemental results, a success and a failure. Labels were AI-reviewed. [Detailed writeup](pasal/WRITEUP.md) · [Interactive case reader](https://huggingface.co/spaces/ilhamfp/PasalBench)

```sh
bash competition/pasal/evaluate.sh
```

Use one H100 with the recorded Halo image and three decoding seeds. Pass the base model ID in place of the default tuned ID to replay the comparator. [Training release](https://huggingface.co/datasets/ilhamfp/Pasal-Evidence-Tool-Training-ID) · [Benchmark](https://huggingface.co/datasets/ilhamfp/PasalBench-Evidence-ID-Fresh)

[Public study](https://huggingface.co/spaces/ilhamfp/PasalBench) · [Competition announcement](https://x.com/ilhamfputra/status/2131116270800277822)

The manifest’s `run.command` also runs from the original Halo checkout. It downloads the fingerprinted evaluator and uses the base model when the checkout has no configured adapter.

Rules read and accepted by @ilhamfp on December 5, 2026.
