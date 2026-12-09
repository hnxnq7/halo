# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal
- Team lead: @hnxnq7
- Branch of the public fork that holds the final code: work

## What changed and why

<!-- Three to six sentences: what you changed, where in Halo, and why it is better. -->

Inkling-2-Mini, post-trained with Halo to turn a research paper's description of an algorithm into code that agrees
with the authors' own implementation. For 35 algorithms from permissively licensed research code (ML, numerical
methods, statistics, computational biology), the model writes implementations, each is run against hidden tests built
from the reference code on fresh inputs, and the 378 completions that pass every test, reasoning kept, train a LoRA
on the text attention (rejection-sampled SFT, `launch/grpo.py` then `launch/train_sft.py`). A first run on hand-written answers with no reasoning,
plus general chat data, made the model worse, so the training data keeps the model's own reasoning. vLLM's Inkling 2
build does not load a merged save, so `pipeline/patch_release.py` folds the adapter into a copy of the release.
Code: `projects/paper2code/`.

## Result

Held-out implement items passed (every hidden test passes), of 20, mean over eval seeds 0-11: **15.58 → 16.25**. Paired bootstrap over items: +0.67 items per seed, 95% interval -0.42 to +1.83, so the gain is not significant on these 20 items. Over seeds 0-5 alone it was 14.67 → 16.0; on seeds 6-11 both models pass 16.5.
20 functions from seven late-2026 papers (code first committed after Inkling-2-Mini's Nov 20 release for 16, on Nov 10-19 for 4); vLLM (halo:vllm-0.34.0rc1.dev1133) on 1x H200,
temperature 0.6, max_tokens 8192; training seed 0.

- Per eval seed, base → ours: 15 → 16, 15 → 17, 14 → 16, 15 → 17, 15 → 15, 14 → 15, 17 → 16, 17 → 17, 17 → 17, 17 → 15, 16 → 18, 15 → 16
- Mean fraction of hidden tests passed: 0.827 → 0.857

## How to reproduce

```bash
python3 projects/paper2code/eval/score_model.py --model thinkingmachines/Inkling-2-Mini --seed 0
```

Runs in Halo's Inkling 2 vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133`) on one 96 GB+ GPU;
measured on H200. `--model` takes the base or our checkpoint, `--seed` 0 to 5.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

- 20 held-out items is a small set: the gain is about 1.3 items on average, and on one seed of six it is 0.
- Single Python functions only, not whole repositories; explain mode and a White Circle policy reward are not trained.
- Offline GRPO, on the base or stacked on SFT, did not beat this SFT model in our runs.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hnxnq7, 2026-12-07
