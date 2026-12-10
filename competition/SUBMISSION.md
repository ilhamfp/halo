# What did gpt-oss learn from Indonesian court evidence?

**Track** `ft-gpt-oss` · **Team lead** @ilhamfp · **Base** `openai/gpt-oss-20b` · **Public submission branch** `pasal-gpt-oss-evidence`

We fitted a Halo LoRA adapter to give a verdict and the minimum set of cited passages that supports it, or to abstain when removing the decisive passage makes the question unanswerable. We paired two versions of each judgment to measure both behaviors together.

**Strict complete pairs improved from 0/120 to 81/120** on 40 distinct judgments, evenly split between Indonesia’s Supreme Court and Constitutional Court. Repeated observations come from decoding seeds 42, 43 and 44. Exact-label gains include format compliance. At three seeds, 89/360 answerable prompts received unwarranted abstentions. [Full study, controls and platforms used](pasal-release/WRITEUP.md)

In a matched follow-up on 20 case-specific decisions, all four cited answers were correct in 23/60 judgment-seed runs for legal training, 15/60 for formatting and 11/60 for base. The gain concentrated in the Constitutional Court. [Matched-control replay](https://huggingface.co/datasets/ilhamfp/PasalBench-gpt-oss-20b-Dev/tree/main/matched-control).

An independent draw of 16 additional judgments yielded 23/48 for the legal adapter, 14/48 for formatting and 15/48 for base. The Supreme Court scores for legal and formatting tied at 10/24. On the Constitutional Court cases legal scored 13/24 and formatting 4/24. The overall paired interval includes zero. [Public citation and score replay](https://huggingface.co/datasets/ilhamfp/PasalBench-gpt-oss-20b-Dev/tree/main/rejection-replication).

```sh
bash competition/pasal-release/evaluate.sh
```

Pass the base Hub ID or the fitted adapter as the first argument. The evaluator downloads the public data and weights. Set `PASAL_DATA` to use a local dataset copy. The measured environment was one H200 per worker, the original Halo image, and batch one. [Halo](https://github.com/whitecircle/halo) · [Base](https://huggingface.co/openai/gpt-oss-20b) · [Source training data](https://huggingface.co/datasets/ilhamfp/Pasal-Evidence-Tool-Training-ID)

[Public study](https://huggingface.co/spaces/ilhamfp/PasalBench-gpt-oss) · [Competition announcement](https://x.com/ilhamfputra/status/2131118966286528877)

The manifest’s `run.command` also runs from the original Halo checkout. It downloads the fingerprinted evaluator and uses the base model when the checkout has no configured adapter.

Rules read and accepted by @ilhamfp on December 5, 2026.
