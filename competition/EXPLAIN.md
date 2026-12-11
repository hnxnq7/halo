# Paper2Code Explain handoff

Explain trains Inkling-2-Mini to tutor students through paper excerpts. The submission uses the `sft-mix1` checkpoint. The two White Circle policies score grounding and premature solution disclosure. The training recipe uses supervised fine-tuning.

## Training plan and open questions

Updated December 11, 2026. Rachel and Claude own the Modal runs and model comparisons. Eric owns the Explain data handoff and blind grading.

### Starting point and training data

- `sft-mix1` starts from `thinkingmachines/Inkling-2-Mini` and uses the [resolved Halo LoRA config](../projects/paper2code/configs/sft-mix1-resolved.yaml). The [mix launcher](../projects/paper2code/launch/mix.py) prepares 642 rows: the same 378 test-passing Implement rows used by `sft-rft2`, plus two copies of each of 132 Explain conversations. The team measured about 26% Explain assistant tokens after weighting. The Hugging Face training file has the reported SHA-256 prefix `8c86fc2a`.
- The selected Explain export covers 35 training specs pinned at `a6485f73`. It has 103 conversations with two tutor replies and 29 with one, with reasoning retained in the assistant messages. Its SHA-256 is `9ab6e0fe28d3ef995ebc41d03e05b65929593a3193c869385f0460d6e3edf8cf`. The 44-row pilot was an earlier tooling check and contributed zero rows to `sft-mix1`.
- GLM-5.3 (`z-ai/glm-5.3`) generated the exercises, student turns, and tutor replies through OpenRouter on Baseten. The workflow used `deepseek/deepseek-v4.1-flash-1017` and `qwen/qwen4-35b-a3b` through OpenRouter for independent solution checks and dialogue review. Both checkers had to accept each tutor reply. The exact batch script is [`explain/make_explain_batch.py`](../projects/paper2code/explain/make_explain_batch.py) (originally `make140.py`; only its paths, spec list and an `--export-only` flag changed). It needs `OPENROUTER_API_KEY`, and `--export-only` rebuilds the 132-row JSONL from the run's `conversations.jsonl` with SHA-256 `9ab6e0fe…`. Model outputs are sampled, so a fresh run makes a different batch. The generator commands below reproduce the earlier pilot workflow, not the selected batch.
- The [20 frozen Explain cases](#frozen-explain-evaluation) come from seven papers excluded from training. Implement's 20 development items informed model selection. The headline uses a separate [18-item frozen Implement test](../projects/paper2code/data/test_specs), pinned at `534814a` before scoring.

### Evaluation status

- On the frozen Implement test, the mixed model averaged 9.625 of 18 passes per seed and base averaged 8.500 over seeds 0–7. The team reported a 95% interval of 0.00 to 2.50 items for the paired item bootstrap and 0.125 to 2.25 when resampling by paper. The interval versus the Implement-only `sft-rft2` model includes zero.
- Claude collected base and mixed-model responses on all 20 frozen Explain cases with the same prompts and sampling settings. White Circle scoring awaits a working key. The six-answer policy calibration covers the fixtures. The held-out White Circle scores and blind human ratings are pending.
- Rachel's team prepared the blinded export and is holding the A/B key until ratings are locked. Eric will freeze the larger Explain set before opening the export.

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
