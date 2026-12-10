# Can legal practice teach Ministral more than JSON formatting?

**Track** `ft-mistral` · **Team lead** @ilhamfp · **Base** `mistralai/Ministral-3-14B-Instruct-2512-BF16` · **Public submission branch** `pasal-mistral-evidence`

We fitted a Halo LoRA adapter to give a verdict and the minimum set of cited passages that supports it, or to abstain when removing the decisive passage makes the question unanswerable. We paired two versions of each judgment to measure both behaviors together.

**Strict complete pairs improved from 0/240 to 165/240** on 80 distinct judgments, evenly split between Indonesia’s Supreme Court and Constitutional Court. Repeated observations come from decoding seeds 42, 43 and 44. Base answers were fenced. Supported claims regressed versus both comparators. A word-overlap rule solved 61/80 pairs and zero all-four sets. [Full study, controls and platforms used](pasal-release/WRITEUP.md)

```sh
bash competition/pasal-release/evaluate.sh
```

Pass the base Hub ID or the fitted adapter as the first argument. The evaluator downloads the public data and weights. Set `PASAL_DATA` to use a local dataset copy. The measured environment was one H200 per worker, the original Halo image, and batch one. [Halo](https://github.com/whitecircle/halo) · [Base](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16) · [Source training data](https://huggingface.co/datasets/ilhamfp/Pasal-Evidence-Tool-Training-ID)

[Public study](https://huggingface.co/spaces/ilhamfp/PasalBench-Ministral) · [Competition announcement](https://x.com/ilhamfputra/status/2131116460563157157)

The manifest’s `run.command` also runs from the original Halo checkout. It downloads the fingerprinted evaluator and uses the base model when the checkout has no configured adapter.

Rules read and accepted by @ilhamfp on December 5, 2026.
