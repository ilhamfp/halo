# What did gpt-oss learn from Indonesian court evidence?

**Track** `ft-gpt-oss` · **Team lead** @ilhamfp · **Base** `openai/gpt-oss-20b` · **Public branch designated for hand-in** `pasal-gpt-oss-evidence`

We fitted a Halo LoRA adapter to give a verdict and the minimum set of cited passages that supports it, or to abstain when removing the decisive passage makes the question unanswerable. We paired two versions of each judgment to measure both behaviors together.

**Strict complete pairs improved from 0/120 to 81/120** on 40 distinct judgments, evenly split between Indonesia’s Supreme Court and Constitutional Court. Repeated observations come from decoding seeds 42, 43 and 44. Exact-label gains include format compliance. At three seeds, 89/360 answerable prompts received unwarranted abstentions. [Full study, controls and platforms used](pasal-release/WRITEUP.md)

```sh
bash competition/pasal-release/evaluate.sh
```

Pass the base Hub ID or the fitted adapter as the first argument. For this private draft, set `PASAL_DATA` to the staged dataset and pass the local adapter directory. The measured environment was one H200 per worker, the original Halo image, and batch one. [Halo](https://github.com/whitecircle/halo) · [Base](https://huggingface.co/openai/gpt-oss-20b) · [Source training data](https://huggingface.co/datasets/ilhamfp/Pasal-Evidence-Tool-Training-ID)

Rules read and accepted by @ilhamfp on December 5, 2026.
