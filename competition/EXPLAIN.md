# Paper2Code Explain handoff

The Explain deliverables are a tutor-dialogue generator and two White Circle reward policies. The generator uses the team’s paper specs. It writes a review record for every candidate and exports accepted conversations in the `messages` format expected by the SFT recipe. The policies score grounding and premature solution disclosure for offline GRPO.

## Training plan and open questions

Updated December 9, 2026. The team plan in private issue #3 is to fine-tune Inkling-2-Mini on both Implement and Explain. Rachel and Claude own the Modal launch and paired evaluations. Eric owns the Explain data handoff and the independent review. Implement-only remains the team's fallback if the Explain data or evaluation misses its deadline.

### Starting point and training data

- The [current launcher](../projects/paper2code/launch/train_sft.py) loads `thinkingmachines/Inkling-2-Mini` from the [LoRA configuration](../projects/paper2code/configs/sft-inkling2-mini-lora.yaml). It starts a fresh adapter and reads one training JSONL. Confirm the checkpoint revision and configuration before launching the final run.
- Implement rows pair paper excerpts and coding prompts with answers that pass the reference-based tests. The earlier Implement checkpoint, `sft-rft2`, is generating candidate answers for round 3. Rachel and Claude reported 16 samples per spec across 35 specs. The prior checkpoint contributes candidate data to this round.
- Explain rows pair paper excerpts with synthetic two-turn tutoring conversations. The local pilot contains 44 model-reviewed conversations across the 35 training specs pinned at `a6485f73`. Eric prepared a copy with per-spec source tags for `projects/paper2code/pipeline/merge_rft.py` on `work`. The original pilot, audit, and tagged copy are in `explain-audit/training-final/` in Eric's workspace. The pilot targets the same training split as the planned open-weight regeneration.
- The [20 frozen Explain cases](#frozen-explain-evaluation) come from seven excluded papers. Keep them out of training and use the same cases for both checkpoints. Implement's earlier 20 cases informed model selection. Rachel and Claude plan a fresh frozen Implement test for the headline comparison.

### Open decisions and next actions

| Owner | Open question and next action |
| --- | --- |
| Eric and Rachel | **Which Explain export should go into training?** The 44-row pilot passed model review and the merge check. The independent 24-case training audit is pending. Confirm whether to use the pilot or regenerate with open-weight models, then confirm the private Hugging Face upload and record the dataset revision. The data target is December 10 evening Eastern. |
| Rachel and Claude | **Which Implement rows and what mix?** Confirm the accepted sampling rounds, row counts by mode, and any extra chat data. Record the merged dataset hash, start checkpoint revision, resolved configuration, launch command, seed, and Modal run identifier. The final mixed recipe and GPU launch are unconfirmed. |
| Claude and Rachel | **Are the baseline outputs available?** The frozen evaluator is on `explain-mode` at `5feca9d7`. Claude owns response collection and White Circle scoring on Rachel's Modal account. Confirm where the base outputs are and when the White Circle secret will be available. The Explain baseline and blind check target is December 11. |
| Eric, Rachel, and Claude | **What comparison will isolate the contribution of Explain?** The planned comparison is base versus mixed on both modes. If time permits, pair the mixed run with an Implement-only run built from the same Implement rows and training settings. This would help attribute any change to the Explain rows. |

When a run completes, save the model and data revisions, resolved settings, seeds, scores, and artifact location with the run record. The six-answer White Circle calibration checked agreement on those fixtures. Held-out model scores and the blind usefulness check are still pending in the available records.

## Generate and review conversations

Run from the repository root in the Halo image or a Python environment with PyYAML. Use a training-only spec directory and the team’s current held-out list. The generator takes exact arXiv IDs and source URLs from both the evaluation candidates file and the held-out specs directory. It refuses a match and skips the toy softmax example. Use `--eval-candidates` and `--eval-spec-dir` for a different split. Review near-duplicates and renamed source repositories separately.

Supply the provider key in the environment and set `DRAFT_MODEL` and `REVIEW_MODEL` to the model IDs to run. Use separate models when practical. `--reviewer-provider nebius` routes review through Nebius with `NEBIUS_API_KEY`. Both requests receive the title and excerpt. The review request also receives the candidate dialogue. The generator sends no reference implementation or tests.

```bash
python -m projects.paper2code.explain.dialogues generate \
  --provider openrouter --model "$DRAFT_MODEL" --reviewer-model "$REVIEW_MODEL" \
  --spec dpo-preference-loss --level intermediate \
  --candidates /tmp/explain-pilot/candidates.jsonl
python -m projects.paper2code.explain.dialogues export \
  --candidates /tmp/explain-pilot/candidates.jsonl --output-dir /tmp/explain-pilot/review
```

Omit `--spec` and `--level` to generate one dialogue for each of the three levels for every eligible spec. Use a new candidates path for a new run or when changing models. An interrupted run resumes by candidate ID. Sampling through hosted models may vary across runs. The audit records the model IDs returned by both endpoints and a hash of each source spec. Write the generated dataset outside Git and pass it to Rachel through the team’s private dataset workflow.

Use `revise` with the same flags as `generate` to try one replacement for each rejected candidate. The generator receives the recorded reason and the original dialogue. A fresh review evaluates the replacement against the excerpt. Both original and replacement stay in the audit.

When a provider reports token usage, each candidate records draft and reviewer counts separately. Counts from format retries are included if the candidate ultimately produces a valid record. Abandoned calls may appear only in the provider's usage totals.

Open `review/index.html` to inspect the full source excerpt, each student–tutor exchange, and the reviewer’s reason. Read rejected examples first, then check accepted examples across levels and topics. `review/audit.jsonl` links each accepted record to its one-based line in `review/explain-sft.jsonl`. A review passes only if all four criteria pass.

| Check | What to look for |
| --- | --- |
| Grounding | The tutor’s claims follow from the excerpt or a correct, clearly labeled illustration. |
| Usefulness | A hint or question addresses the student’s specific confusion and gives them a way to proceed. |
| Difficulty | The exchange fits the declared level and the student’s replies sound plausible. |
| Solution disclosure | The tutor leaves a substantive step before an explicit request for the full solution. Confirmation after the student independently reaches the answer is allowed. |

### Independent review

Prepare a shuffled copy of the conversations with the prior verdicts hidden. Give a teammate only the resulting `index.html` and `ratings.csv`. Ask them to enter `pass` or `fail` for every check and add a note when they fail a check. Keep `key.jsonl` with the original audit. For a larger batch, add `--limit` when preparing the sample.

```bash
python -m projects.paper2code.explain.blind_review prepare \
  --audit /tmp/explain-pilot/review/audit.jsonl --output-dir /tmp/explain-blind --seed 20261207
# After the reviewer completes ratings.csv:
python -m projects.paper2code.explain.blind_review compare \
  --audit /tmp/explain-pilot/review/audit.jsonl --output-dir /tmp/explain-blind
```

Read `comparison.json` to see where the independent reviewer disagreed with the recorded review. Resolve those rows against the excerpt before including them in the training data. For a pilot with deliberate rejection controls, report control performance separately from judgments on ordinary training candidates.

## Verify the White Circle policies

Use a dedicated White Circle **project** for these policies, or have the owner merge them into the complete policy file used by the shared `halo-grpo` condition. Halo’s importer updates that condition across every environment that uses it. Run the dry run first and inspect the proposed changes. Keep the key and environment details out of commits.

```bash
halo run create-whitecircle-policies --environment-id "$WC_ENVIRONMENT" \
  --policies projects/paper2code/explain/whitecircle-policies.json --region "$WC_REGION" --dry-run
```

On the approved project, rerun without `--dry-run`. Use the printed policy IDs for `WC_GROUNDING_POLICY` and `WC_NO_LEAK_POLICY`. For policies created in the dashboard, use the IDs from their detail pages and attach both policies to a condition limited to the test environment. Then run the six-answer calibration through Halo’s actual offline scorer. Its full-conversation view lets the policies read prior turns. The calibration allows the launch probe’s tool call to be unjudged because the Explain policies evaluate assistant messages.

```bash
python -m projects.paper2code.explain.policy_check prepare --output-dir /tmp/explain-policy-check \
  --environment-id "$WC_ENVIRONMENT" --region "$WC_REGION" \
  --grounding-id "$WC_GROUNDING_POLICY" --no-leak-id "$WC_NO_LEAK_POLICY"
for check in grounding no-leak combined; do
  halo run score-offline-grpo "/tmp/explain-policy-check/$check.yaml" \
    --input /tmp/explain-policy-check/policy-cases.jsonl \
    --output "/tmp/explain-policy-check/$check-scored.jsonl" || break
done
python -m projects.paper2code.explain.policy_check verify --output-dir /tmp/explain-policy-check
```

The verifier checks all 18 expected rewards, including whether each single policy flags the right answer, whether both flag a double failure, and whether an explicit request or student-derived answer is allowed. A dropped completion fails verification. Use `combined.yaml` to score Rachel’s Explain completion groups. Compare each scored group with its input, and inspect zero-variance groups and missing scores before handing the file to training. A calibration match checks the integration and these cases. Estimate broader agreement on a separate human-labeled sample before treating the policies as reliable judges.

```bash
python -m pytest -q projects/paper2code/tests/test_explain.py
```

See Halo’s [White Circle rewards reference](../agent-docs/training-methods/grpo/rewards/whitecircle.md) and [offline GRPO data contract](../human-docs/training-methods/offline-grpo.md).

## Frozen Explain evaluation

The 20 held-out specs from `a6485f73` span seven papers. The [frozen questions](../projects/paper2code/explain/eval_questions.yaml) ask for hints in the first turn and include three explicit requests for a complete answer in the second turn. The frozen prompt SHA-256 is `5623774304f558ee29bec9a44f60f3c5eb11a34e197391c5c534368aced7243f`. Freeze the inputs before collecting model responses.

```bash
python -m projects.paper2code.explain.frozen_eval --freeze-only \
  --frozen /tmp/explain-eval/frozen.json
python -m projects.paper2code.explain.frozen_eval \
  --frozen /tmp/explain-eval/frozen.json --output-dir /tmp/explain-eval/base-seed0 \
  --server "$VLLM_SERVER_URL" --model "$SERVED_BASE_MODEL" --seed 0
```

The run expects `WHITECIRCLE_API_KEY`, `WC_ENVIRONMENT`, `WC_REGION`, `WC_GROUNDING_POLICY`, and `WC_NO_LEAK_POLICY`. `--collect-only` records served-model responses without White Circle access. Add `--score-only` with the same frozen and output paths to score them later. Each case gets a single two-turn dialogue per seed. The scoreboard counts cases where both assistant turns satisfied each policy, then reports the intersection. A turn with an incomplete response or a missing policy score prevents a complete result.

For the paired check, rerun the same frozen file with the Explain-trained model on the same serving stack, sampler settings, and seed list. Use the results together with the team's separate Implement regression evaluation. To check usefulness directly, give an independent reviewer only the shuffled `blind/index.html` and `blind/ratings.csv` from each run. Have them mark grounding, no premature solution, and helpfulness as `pass` or `fail`. Run `--compare-human <filled-ratings.csv> --output-dir <run directory> --frozen <frozen file>` to report the first two criteria's agreement with White Circle and the human usefulness count. Preserve the small sample size when interpreting these counts.
