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
with the authors' own implementation, and to tutor on the same material. For 35 algorithms from permissively licensed
research code, the model writes implementations, each runs against hidden tests built from the reference code on
fresh inputs, and the 378 completions that pass every test, reasoning kept, are kept (rejection-sampled SFT,
`launch/grpo.py`). Eric's 132 two-turn Explain conversations on the same algorithms (hints before answers, grounded in
the excerpt) are added twice, about 26% of the trained tokens, and one LoRA on the text attention trains on both
(`launch/mix.py`, `launch/train_sft.py`). The Implement rows alone barely moved the held-out score; with the Explain
rows it also gave fewer answers stuck in reasoning on the development set (9 of 240 against 22). vLLM's Inkling 2 build does not load a merged save, so
`pipeline/patch_release.py` folds the adapter into a copy of the release. Code: `projects/paper2code/`.

## Result

Development set (`data/eval_specs`, what `eval_command` scores): held-out implement items passed (every hidden test
passes), of 20, mean over seeds 0-11: **15.58 → 16.66**. Mean fraction of hidden tests passed: 0.827 → 0.875. We used
these items to choose among training variants.

Frozen test set (`data/test_specs`, 18 functions from nine papers posted after Nov 21, 2026, committed at `534814a`
before any model was scored on it, scored once on seeds 0-7): **8.50 → 9.62** items per seed; mean fraction of hidden
tests passed 0.473 → 0.542. The model was chosen on the development set before this run.

- Per test seed, base → ours: 7 → 10, 11 → 10, 7 → 8, 9 → 11, 9 → 9, 8 → 8, 8 → 10, 9 → 11
- Per dev seed, base → ours: 15 → 17, 15 → 15, 14 → 15, 15 → 18, 15 → 17, 14 → 16, 17 → 17, 17 → 19, 17 → 16,
  17 → 15, 16 → 20, 15 → 15

vLLM (halo:vllm-0.34.0rc1.dev1133) on 1x H200, temperature 0.6, max_tokens 8192; training seed 0.

## How to reproduce

```bash
python3 projects/paper2code/eval/score_model.py --model thinkingmachines/Inkling-2-Mini --seed 0
python3 projects/paper2code/eval/score_model.py --model thinkingmachines/Inkling-2-Mini --split test --seed 0
```

Runs in Halo's Inkling 2 vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133`) on one 96 GB+ GPU;
measured on H200. `--model` takes the base or our checkpoint. Five test items import scipy, which that image lacks:
install it first (`pip install scipy`), or the script counts those items as failed for every model.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

- Small held-out sets: the test gain is about one item, and its 95% interval (+0.00 to +2.50) reaches zero. Against
  the Implement-only model the interval is -0.12 to +2.38, so the Explain rows' contribution is uncertain.
- About 40% of test answers, from the base and from this model alike, are still reasoning when the 8192-token budget
  runs out, mostly on six items no model passes.
- Single Python functions only, not whole repositories.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hnxnq7, 2026-12-07
- Rules read and accepted by: @ericluap, 2026-12-07
