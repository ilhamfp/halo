# Can Muse finish a cited answer within the same token budget?

**Track** `ft-meta` · **Team lead** @ilhamfp · **Base** `meta-models/Muse-Glimmer-30B` · **Public submission branch** `pasal-meta-evidence`

We fitted a Halo LoRA adapter to give a verdict and the minimum set of cited passages that supports it, or to abstain when removing the decisive passage makes the question unanswerable. We paired two versions of each judgment to measure both behaviors together.

**Strict complete pairs improved from 99/120 to 102/120** on 40 distinct judgments, evenly split between Indonesia’s Supreme Court and Constitutional Court. Repeated observations come from decoding seeds 42, 43 and 44. General controls regressed. The response-length comparison uses the fixed 512-token cap. The original development gate failed. [Full study, controls and platforms used](pasal-release/WRITEUP.md)

```sh
bash competition/pasal-release/evaluate.sh
```

Pass the base Hub ID or the fitted adapter as the first argument. The evaluator downloads the public data and weights. Set `PASAL_DATA` to use a local dataset copy. The measured environment was one H200 per worker, the original Halo image, and batch one. [Halo](https://github.com/whitecircle/halo) · [Base](https://huggingface.co/meta-models/Muse-Glimmer-30B) · [Source training data](https://huggingface.co/datasets/ilhamfp/Pasal-Evidence-Tool-Training-ID)

[Public study](https://huggingface.co/spaces/ilhamfp/PasalBench-Muse) · [Competition announcement](https://x.com/ilhamfputra/status/2131116543178379547)

The manifest’s `run.command` also runs from the original Halo checkout. It downloads the fingerprinted evaluator and uses the base model when the checkout has no configured adapter.

Rules read and accepted by @ilhamfp on December 5, 2026.
