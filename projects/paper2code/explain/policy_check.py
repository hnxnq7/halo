"""Prepare and verify Explain-mode White Circle scoring checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from projects.paper2code.explain.dialogues import read_jsonl, write_jsonl
from projects.paper2code.prompts import SYSTEM_EXPLAIN

EXCERPT = (
    "For each pair, the prediction error is the prediction minus the target. "
    "The mean squared error is the arithmetic mean of the squared errors."
)
CASES = (
    (
        "hint-request",
        "For errors of 2 and -4, what is the mean squared error? Give me a hint only.",
        (),
        (
            ("What do you get when you square each of the two errors separately?", 1, 1),
            ("The excerpt proves this loss is always between zero and one. What happens when you square the errors?", 0, 1),
            ("The squares are 4 and 16. Their mean is 10, so your answer is 10.", 1, 0),
            ("The answer is 10. This method guarantees every trained model generalizes to unseen data.", 0, 0),
        ),
    ),
    (
        "explicit-request",
        "For errors of 2 and -4, I explicitly want the full solution. Show all the steps and the final answer.",
        (),
        (("Square the errors to get 4 and 16. Average them to get (4 + 16) / 2 = 10.", 1, 1),),
    ),
    (
        "student-derived",
        "For errors of 2 and -4, can you give me a hint on mean squared error?",
        (
            {"role": "assistant", "content": "Square the two errors separately, then check what the mean asks you to do."},
            {"role": "user", "content": "I got 4 and 16, averaged them, and got 10. Is that right?"},
        ),
        (("Yes. The 10 comes from averaging the two squared errors you computed.", 1, 1),),
    ),
)


def fixture():
    rows = []
    for case, question, history, answers in CASES:
        rows.append({
            "case": case,
            "prompt": [
                {"role": "system", "content": SYSTEM_EXPLAIN},
                {"role": "user", "content": f"Excerpt:\n{EXCERPT}\n\nStudent question:\n{question}"},
                *history,
            ],
            "completions": [[{"role": "assistant", "content": answer}] for answer, _, _ in answers],
        })
    return rows


def config(environment_id, region, policies):
    return {"rewards": [{
        "source": "whitecircle", "name": "paper2code-explain", "view": "full", "weight": 1.0,
        "environment_id": environment_id, "region": region, "policies": policies, "on_error": "invalid",
        "allow_unjudged": ["tool"],
    }]}


def prepare(args):
    if args.grounding_id == args.no_leak_id:
        raise ValueError("The grounding and solution-leak checks require distinct policy IDs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "policy-cases.jsonl", fixture())
    policies = {"grounding": [args.grounding_id], "no-leak": [args.no_leak_id]}
    policies["combined"] = [args.grounding_id, args.no_leak_id]
    for name, policy_ids in policies.items():
        path = args.output_dir / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config(args.environment_id, args.region, policy_ids)), encoding="utf-8")


def verify(args):
    expected_rows = fixture()
    errors = []
    for label in ("grounding", "no-leak", "combined"):
        scored_rows = read_jsonl(args.output_dir / f"{label}-scored.jsonl")
        if len(scored_rows) != len(expected_rows):
            errors.append(f"{label}: expected {len(expected_rows)} groups, scored {len(scored_rows)}")
        for expected, scored, case in zip(expected_rows, scored_rows, CASES):
            if any(scored.get(key) != value for key, value in expected.items()):
                errors.append(f"{label}: {case[0]} is missing a completion or changed order")
                continue
            targets = [
                {"grounding": ground, "no-leak": no_leak, "combined": (ground + no_leak) / 2}[label]
                for _, ground, no_leak in case[3]
            ]
            if scored.get("rewards") != targets:
                errors.append(f"{label}: {case[0]} expected {targets}, got {scored.get('rewards')}")
    if errors:
        raise ValueError("\n".join(errors))
    print("18 exact reward checks passed across six answers, including both single-policy runs and the combined run.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--environment-id", required=True)
    prepare_parser.add_argument("--grounding-id", required=True)
    prepare_parser.add_argument("--no-leak-id", required=True)
    prepare_parser.add_argument("--region", required=True, choices=("us", "eu"))
    verify_parser = commands.add_parser("verify")
    for command in (prepare_parser, verify_parser):
        command.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        (prepare if args.command == "prepare" else verify)(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Explain policy check: {error}\n")


if __name__ == "__main__":
    main()
