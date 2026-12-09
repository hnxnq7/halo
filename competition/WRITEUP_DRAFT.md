# paper2code: teaching Inkling-2-Mini to implement research papers

DRAFT for the HuggingFace Space writeup. Fill the links marked TODO once the model and data are public.

Team lead: @hnxnq7. Track: ft-inkling. Partner track: modal.

## What we did and why

Reading a paper is one thing; turning its equations into code that matches what the authors actually ran is where
students and researchers lose days. Off-by-one conventions, which quantile, whether a standard deviation is the
sample or population one, where a constant enters a loss: the paper often says it in passing and the code depends on
it. We post-trained Inkling-2-Mini with Halo to get these details right more often, and measured it on papers the
model cannot have seen.

## Method

1. Tasks with ground truth. For 35 algorithms from permissively licensed research code (MIT, Apache-2.0, BSD:
   preference losses such as SimPO, ORPO and DPO, RL advantages such as GAE and Dr. GRPO, quantizers such as GPTQ,
   AWQ and SmoothQuant, diffusion schedules, scVI likelihoods, conformal prediction, prediction-powered inference and
   more) we wrote a short excerpt in the paper's terms, a signature and a docstring, and pinned the authors' function
   at a commit as the reference. Each task has an input generator, so every seed draws fresh test inputs, and a
   deliberately wrong implementation that the tests must reject.
2. Self-generated data, filtered by tests. The base model wrote 8 implementations per prompt (35 tasks x 3 prompt
   phrasings), each run in a sandbox against the reference on new inputs. We kept up to two distinct completions per
   prompt that passed every test, with the model's reasoning, then repeated this once from the first fine-tuned model:
   378 rows.
3. LoRA SFT with Halo. r=32 on the text tower's attention, 2 epochs, learning rate 5e-5, one H200
   (`projects/paper2code/launch/train_sft.py`).
4. Serving. vLLM's Inkling 2 build refuses a merged Inkling-2-Mini save, so `pipeline/patch_release.py` folds the
   adapter into a copy of the release under the release's tensor names.

What did not work: our first run trained on clean answers without reasoning, plus general chat data. The model then
often never left its reasoning channel, and dropped to about 10 of 20. Offline GRPO on the same tests helped about as
much as SFT, and stacking GRPO on SFT did not add to it.

## Results

Held-out set: 20 functions from seven late-2026 papers (DiffusionPOND, OPSE, MACaQ, Level of Detail Attention,
ProbFormer, DaWin and a complex-valued network paper). Code for 16 items was first committed after Inkling-2-Mini's
release on Nov 20, for 4 on Nov 10-19. No paper is shared with training, though two items are close to training topics
(group-normalized advantages, round-to-nearest quantization). No 13-token sequence of eval code appears in the
training code. One H200, temperature 0.6, up to 8192 tokens,
eval seeds 0 to 11.

| Model | Passed per seed (of 20) | Mean | Mean fraction of tests passed |
|---|---|---|---|
| Inkling-2-Mini | 15, 15, 14, 15, 15, 14, 17, 17, 17, 17, 16, 15 | 15.58 | 0.827 |
| paper2code (ours) | 16, 17, 16, 17, 15, 15, 16, 17, 17, 15, 18, 16 | 16.25 | 0.857 |

Paired bootstrap over items: +0.67 items per seed, 95% interval -0.42 to +1.83, not significant. The first six seeds
alone showed 14.67 vs 16.0; the next six showed 16.5 for both.

## How to reproduce

```bash
python3 projects/paper2code/eval/score_model.py --model thinkingmachines/Inkling-2-Mini --seed 0
python3 projects/paper2code/eval/score_model.py --model <TODO model repo> --seed 0
```

Both run in `public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133` on one 96 GB+ GPU.

## Third-party materials

- Base model: thinkingmachines/Inkling-2-Mini (Apache-2.0).
- Reference implementations: the repositories pinned in each spec under `projects/paper2code/data/specs/` and
  `data/eval_specs/`, all MIT, Apache-2.0 or BSD.
- Training framework: Halo.

## Platforms used

- Modal: every GPU job ran on Modal H200s: serving and scoring with vLLM, sampling the training data, LoRA SFT and
  offline GRPO, folding adapters, and uploads to HuggingFace. TODO: total GPU hours from the Modal dashboard.

## Limits

- 20 held-out items is small; the gain is about 1.3 items on average and 0 on one seed of six.
- Single Python functions, not whole repositories.
