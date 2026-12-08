import json
from argparse import Namespace
from pathlib import Path

import pytest

from projects.paper2code.explain import dialogues, policy_check
from projects.paper2code.prompts import SYSTEM_EXPLAIN


def review(passed=True):
    return {**{check: passed for check in dialogues.CHECKS}, "reason": "Specific check finding"}


def test_generator_review_resume_and_export(tmp_path, monkeypatch):
    sources = dialogues.load_sources(dialogues.DATA / "specs", dialogues.DATA / "eval_candidates.json")
    spec_id = "dpo-preference-loss"
    turns = ["Where does the reference enter?", "Compare the gaps.", "I see two differences.", "Which is subtracted?"]
    calls = []

    def request(provider, model, system, payload, temperature):
        calls.append((provider, model, system))
        assert payload["excerpt"] == sources[spec_id]["excerpt"]
        assert "reference" not in payload
        return ({"turns": turns} if system == dialogues.GENERATOR_PROMPT else review(), model)

    monkeypatch.setattr(dialogues, "request_object", request)
    args = Namespace(
        provider="openrouter", model="draft-model", reviewer_provider="nebius", reviewer_model="review-model",
        level=["advanced", "advanced"], spec=[spec_id], candidates=tmp_path / "candidates.jsonl",
    )
    records = dialogues.generate(args, sources)
    assert dialogues.generate(args, sources) == records
    assert len(calls) == 2
    assert [call[:2] for call in calls] == [("openrouter", "draft-model"), ("nebius", "review-model")]

    rejected = {**records[0], "id": "reject", "review": review(False)}
    duplicate = {**records[0], "id": "duplicate"}
    training, audit = dialogues.export_rows(sources, [rejected, *records, duplicate])
    assert [item["accepted"] for item in audit] == [False, True, False]
    assert audit[2]["duplicate"]
    assert audit[1]["training_line"] == 1
    assert list(training[0]) == ["messages"]
    messages = training[0]["messages"]
    assert messages[0] == {"role": "system", "content": SYSTEM_EXPLAIN}
    assert sources[spec_id]["excerpt"] in messages[1]["content"]
    assert [message["role"] for message in messages[1:]] == list(dialogues.ROLES)
    with pytest.raises(ValueError, match="changed source"):
        dialogues.export_rows(sources, [{**records[0], "source_sha256": "old"}])


def test_excludes_evaluation_papers_by_arxiv_and_omits_toy(tmp_path):
    eval_path = tmp_path / "eval.json"
    eval_path.write_text(json.dumps([{"arxiv": "2305.18290v2"}]))
    with pytest.raises(ValueError, match="Held-out paper"):
        dialogues.load_sources(dialogues.DATA / "specs", eval_path)
    eval_path.write_text("[]")
    sources = dialogues.load_sources(dialogues.DATA / "specs", eval_path)
    assert "toy-stable-softmax" not in sources


def test_policy_definition_and_exact_verification(tmp_path, capsys):
    policies = json.loads(Path(policy_check.__file__).with_name("whitecircle-policies.json").read_text())
    assert set(policies) == {"paper2code-explain-grounding", "paper2code-explain-no-leak"}
    for rules in policies.values():
        assert len(rules) == 1
        assert set(rules[0]) == {"name", "allowed_content", "flagged_content"}
        assert rules[0]["allowed_content"] and rules[0]["flagged_content"]
    args = Namespace(output_dir=tmp_path, environment_id="test", region="us", grounding_id="g", no_leak_id="l")
    policy_check.prepare(args)
    rows = dialogues.read_jsonl(tmp_path / "policy-cases.jsonl")
    for name, rewards in {
        "grounding": [[1, 0, 1, 0], [1], [1]],
        "no-leak": [[1, 1, 0, 0], [1], [1]],
        "combined": [[1, 0.5, 0.5, 0], [1], [1]],
    }.items():
        dialogues.write_jsonl(tmp_path / f"{name}-scored.jsonl", [
            {**row, "rewards": result} for row, result in zip(rows, rewards)
        ])
    policy_check.verify(args)
    assert "18 exact reward checks" in capsys.readouterr().out
    rows[0]["completions"].pop()
    dialogues.write_jsonl(tmp_path / "combined-scored.jsonl", rows)
    with pytest.raises(ValueError, match="missing a completion"):
        policy_check.verify(args)
