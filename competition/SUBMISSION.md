# PasalBench Evidence ID

**Track** `ft-gemma` · **Base** `google/gemma-4-E4B-it` · **Partner** Modal · **Team lead** @ilhamfp · **Public fork branch** `pasal-evidence-final-2026`

A reader supplies a claim and numbered passages from an Indonesian judgment. The model must say whether the excerpts establish the claim, contradict it or leave it unresolved. An answer earns full credit for the correct verdict and only the passages needed to establish it. We trained a rank-16 Halo 1.3.0 adapter on 1,522 legal examples and 192 synthetic tool requests so it could preserve raw JSON tool calls while learning when to abstain.

## Result

On 30 fresh July-onward case families, base Gemma scored 86.67% and the selected adapter scored 92.78%. The paired improvement was +6.11 percentage points (95% family-bootstrap interval 1.11 to 12.78). Each family was tested twice at each of three seeds. V2 outscored base 167 to 156 on the 180 answers, and H200 reproduced 167 for v2 and 155 for base. The first adapter scored 169 on H100. V2 recovered the raw JSON tool calls that had regressed with v1 (60/60 vs. 54/60). On the 26 separate May–June families the gain was 2.56 points (95% interval −7.05 to +12.18). The six-case reserve was too small for a precise estimate. [Writeup](https://huggingface.co/spaces/ilhamfp/PasalBench)

## Reproduce

Use one H100 with the Halo image pinned in the manifest under `extra.image`. From the fork root, these commands save raw predictions and scores for each model at seeds 42, 43 and 44.

```bash
bash competition/pasal/evaluate.sh google/gemma-4-E4B-it 42 43 44
bash competition/pasal/evaluate.sh ilhamfp/Pasal-Gemma-4-E4B-Evidence-v2 42 43 44
```

The training command and complete inputs are in the manifest. The independent H200 replay used the same public model and data revisions with anonymous downloads. [Training data](https://huggingface.co/datasets/ilhamfp/Pasal-Evidence-Tool-Training-ID) · [Fresh evaluation](https://huggingface.co/datasets/ilhamfp/PasalBench-Evidence-ID-Fresh)

## Attribution and limits

The entry builds on White Circle Halo, Google Gemma, Qwen, Mistral and the earlier PasalBench release. The primary test includes 30 case families. The July-onward target of 100 was missed. MA/MK decisions frequently share procedural wording. Labels were AI-reviewed. The evaluation measures reading supplied passages. The model does not retrieve decisions.

Rules read and accepted by @ilhamfp on December 5, 2026.
