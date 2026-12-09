# Team plan to the cutoff (Dec 13, 11:59 PM PT)

For Rachel (@hnxnq7, team lead), Eric (@ericluap) and our coding agents. Read AGENTS.md first; this page does not
change any rule there. Last updated Dec 8, 11:40 PM ET.

## Objective

Place in the top 3 of track `ft-inkling`, and enter the Modal partner track (plus OpenRouter, Nebius and White
Circle if Explain uses them and we document how much ran there).

## Where we are (measured; per-item results in `projects/paper2code/results/`)

- Implement mode: LoRA SFT of Inkling-2-Mini on its own test-passing answers (rejection-sampled, reasoning kept).
- The 20 eval items in `data/eval_specs/`: base 15.58 passed per seed, sft-rft2 16.25 (twelve seeds; +0.67, 95% interval
  -0.42 to +1.83, not significant; the first six seeds alone gave 14.67 vs 16.0). We used these items to choose among five variants, so they are now the development set, not the test.
- No regression: HumanEval 154 vs 153 of 164, GSM8K 188 vs 190 of 200 (base vs sft-rft2).
- Model and data are on HuggingFace as private repos (hnxnq7/paper2code-inkling-2-mini, -sft). Nothing is public yet.

## Plan

1. Implement mode (Rachel + Claude):
   - Training data that reasons shorter and leans on hard prompts (sft-short, scoring now).
   - More training tasks (target 60-70 algorithms across ML, statistics, numerical methods, scientific computing),
     16 samples per prompt, two rounds of rejection-sampled SFT.
   - A new frozen test set: about 30 items from papers posted after Nov 20 with permissively licensed code, some with
     the excerpt's giveaway hints removed. Written and committed before any model is scored on it, scored once,
     8 samples per item. This is the headline number.
2. Explain mode (Eric): see below.
3. Submission (Rachel decides each public step): public HF repos, writeup on an HF Space, X post, public fork,
   manifest with `final_review: true`. Target: everything public by Dec 12 evening ET, leaving a day of margin.

## Eric's tasks (explain mode)

Your tooling is on `explain-mode` (674771c). Rachel reviews it and merges it into `work`.

1. Generate the Explain dataset with `explain/dialogues.py`: every training spec in `data/specs/` at all three
   levels, with the blind review and one revision round. Prefer open-weight models for drafting and reviewing, so
   that the data can be published. Record the model ids and token counts, which go into the writeup's Platforms used
   section for OpenRouter or Nebius. Keep the data out of Git; hand Rachel the accepted `explain-sft.jsonl` and the
   audit. Target: Dec 10 evening ET.
2. Build the Explain eval, frozen before any training: dialogues on the held-out papers in `data/eval_specs/` (never
   in training), scored by the two White Circle policies (grounding, no-leak) through Halo's offline scorer, plus a
   blind human check of a sample to report agreement. One command that scores a served model, like
   `eval/score_model.py` does for implement mode. Report base model numbers first. Target: Dec 11.
3. With Rachel's White Circle key: run the policy calibration (`explain/policy_check.py`) and keep its output as
   evidence. If time allows, score sampled Explain completions for an offline GRPO round.
4. Training: Rachel or Claude adds the Explain rows to the next SFT run and reruns both evals, so we show that
   Explain improves and Implement does not regress.

## Ground rules for everyone

- Never train on, or tune prompts against, anything in `data/eval_specs/` or the new test set.
- Never write a number that was not measured; never round in our favour.
- Nothing public (HF, Space, X, fork) and no pushes to whitecircle/halo without Rachel's explicit OK.
- Secrets never go in commits; keys stay in `.env` or Modal secrets.
- Commit to `work` (or a branch Rachel merges), with the attribution lines AGENTS.md asks for.
