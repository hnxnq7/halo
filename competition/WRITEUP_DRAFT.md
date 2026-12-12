# paper2code: teaching Inkling-2-Mini to implement research papers

Team lead: @hnxnq7. Track: ft-inkling. Partner track: modal.

Code: [github.com/hnxnq7/halo](https://github.com/hnxnq7/halo/tree/work/projects/paper2code) (branch `work`).
Model: [hnxnq7/paper2code-inkling-2-mini](https://huggingface.co/hnxnq7/paper2code-inkling-2-mini).
Training data: [hnxnq7/paper2code-inkling-2-mini-sft](https://huggingface.co/datasets/hnxnq7/paper2code-inkling-2-mini-sft).

## What we did and why

Reading a paper is one thing; turning its equations into code that matches what the authors actually ran is where
students and researchers lose days. Off-by-one conventions, which quantile, whether a standard deviation is the
sample or population one, where a constant enters a loss: the paper often says it in passing and the code depends on
it. We post-trained Inkling-2-Mini with Halo to get these details right more often, and to tutor on the same material
(explain the excerpt, give hints before answers), and measured it on papers the model cannot have seen.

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
3. Explain rows. 132 two-turn tutoring conversations on the same 35 algorithms: a student who is wrong, stuck,
   fishing for the answer, done, or just curious, and a tutor that answers from the excerpt and gives hints before
   solutions unless asked. GLM-5.3 wrote them; DeepSeek V4.1 Flash and Qwen4-35B each had to pass every tutor reply. We
   include them twice, about 26% of the trained tokens.
4. LoRA SFT with Halo. r=32 on the text tower's attention, 2 epochs, learning rate 5e-5, one H200, on the 378
   Implement rows and the Explain rows together (`projects/paper2code/launch/mix.py`, `launch/train_sft.py`).
5. Serving. vLLM's Inkling 2 build refuses a merged Inkling-2-Mini save, so `pipeline/patch_release.py` folds the
   adapter into a copy of the release under the release's tensor names.

What did not work: our first run trained on clean answers without reasoning, plus general chat data. The model then
often never left its reasoning channel, and dropped to about 10 of 20. Offline GRPO on the same tests helped about as
much as SFT, and stacking GRPO on SFT did not add to it. More self-training rounds on the same tasks, a third epoch,
and adding 370 short completions from nine new science tasks all scored at or below the model we kept.

## Results

We report two held-out sets. Both use one H200, temperature 0.6 and up to 8192 tokens; each seed draws fresh test
inputs, and an item passes when every hidden test passes.

**Frozen test set.** 18 functions from nine papers posted after Nov 21, 2026 (PanBase pan-sharpening, the Gaffke
confidence interval, a quantum Stockwell transform, short-term synaptic plasticity, SPECTRA-RCWA, isotypic spectral
schemes, UnicornNet, design effects for LLM evals, SOTS), whose code was first committed on or after Nov 22. We
committed the items before scoring any model on them, chose our model on the development set first, and scored each
model once, on seeds 0-7.

| Model | Passed per seed (of 18) | Mean | Mean fraction of tests passed |
|---|---|---|---|
| Inkling-2-Mini | 7, 11, 7, 9, 9, 8, 8, 9 | 8.500 | 0.474 |
| Implement rows only | 8, 10, 9, 8, 8, 8, 10, 8 | 8.625 | 0.484 |
| paper2code (ours) | 10, 10, 8, 11, 9, 8, 10, 11 | 9.625 | 0.542 |

Paired bootstrap over items, against the base: +1.125 items per seed, 95% interval +0.00 to +2.50 (3.9% of resamples
at or below zero); clustered by paper, +0.125 to +2.25. Half the gain comes from one item (rcwa-normal-tensor, 2 to 6
of 8). The Implement rows alone barely moved the score; the gain came when the Explain rows joined them,
though against the Implement-only model the interval is -0.12 to +2.38.

**Development set.** 20 functions from seven late-2026 papers (DiffusionPOND, OPSE, MACaQ, Level of Detail
Attention, ProbFormer, DaWin and a complex-valued network paper; code first committed after Inkling-2-Mini's Nov 20
release for 16 items, on Nov 10-19 for 4), seeds 0-11. We used it to choose among training variants.

| Model | Mean passed per seed (of 20) | Mean fraction of tests passed |
|---|---|---|
| Inkling-2-Mini | 15.59 | 0.828 |
| Implement rows only | 16.25 | 0.857 |
| paper2code (ours) | 16.66 | 0.875 |

No paper is shared between training and either held-out set. The largest 13-token overlap between held-out and
training code is 0.1%, all of it docstring separator lines in nine science specs that sft-mix1 did not train on.

**General ability** (no regression): HumanEval pass@1 0.940 → 0.963 (164 problems) and GSM8K accuracy 0.940 → 0.955
(first 200 test problems), base → this model, seed 0 (`eval/regression.py`).

## How to reproduce

```bash
python3 projects/paper2code/eval/score_model.py --model thinkingmachines/Inkling-2-Mini --seed 0
pip install scipy && python3 projects/paper2code/eval/score_model.py --model hnxnq7/paper2code-inkling-2-mini --split test --seed 0
python3 projects/paper2code/eval/score_model.py --model hnxnq7/paper2code-inkling-2-mini --split eval --seed 0
```

Both run in `public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133` on one 96 GB+ GPU; five test items need scipy.

## Third-party materials

- Base model: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0),
  the release current on Dec 5, 2026.
- Training framework and serving image: Halo 1.3.0 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0` for training, the
  Inkling 2 vLLM image `halo:vllm-0.34.0rc1.dev1133` for serving; that tag later moved to the 1.3.1 build).
- Reference implementations: the 51 repositories pinned by commit in `projects/paper2code/data/specs/`,
  `data/eval_specs/` and `data/test_specs/`, all MIT, Apache-2.0 or BSD, with their licences in
  `projects/paper2code/THIRD_PARTY_NOTICES.txt`.
- Explain rows: generated by `z-ai/glm-5.3` (modified MIT licence) through OpenRouter (served by Baseten), and checked
  by `deepseek/deepseek-v4.1-flash-1017` and `qwen/qwen4-35b-a3b` through OpenRouter.
- Regression check: HumanEval (164 problems) and the first 200 GSM8K test problems.

## Platforms used

- Modal: every GPU job ran on Modal H200s as deployed apps: serving and scoring with vLLM, sampling and test-filtering
  the training data, LoRA SFT and offline GRPO with Halo, folding adapters into the release, the Explain eval, and the
  HuggingFace uploads (`projects/paper2code/launch/`). From Dec 5 to Dec 11, 2026: $90.73 in total, $86.41 of it H200
  time, about 17.3 H200-hours at $4.99 per hour (Modal billing report).
- OpenRouter (Baseten for GLM-5.3): generating and checking the Explain rows.

## Limits

- Small held-out sets: the test gain is about one item and its interval reaches zero.
- About 40% of test answers, from the base and from our model alike, end without a final answer within the
  8192-token budget; four test items are never passed by any model.
- Single Python functions, not whole repositories.
