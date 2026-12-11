import json
from argparse import Namespace
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError

import pytest

from projects.paper2code.explain import blind_review, dialogues, frozen_eval, policy_check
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
        return (review() if system == dialogues.REVIEW_PROMPT else {"turns": turns}, model, {"total_tokens": 11})

    monkeypatch.setattr(dialogues, "request_object", request)
    args = Namespace(
        provider="openrouter", model="draft-model", reviewer_provider="nebius", reviewer_model="review-model",
        level=["advanced", "advanced"], spec=[spec_id], candidates=tmp_path / "candidates.jsonl",
    )
    records = dialogues.generate(args, sources)
    assert records[0]["usage"] == {"generator": {"total_tokens": 11}, "reviewer": {"total_tokens": 11}}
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
    dialogues.write_jsonl(args.candidates, [rejected])
    calls.clear()
    revised = dialogues.revise(args, sources)
    assert revised[0] == rejected
    assert revised[1]["revises"] == "reject"
    assert revised[1]["review"]["grounded"]
    assert dialogues.revise(args, sources) == revised
    assert [call[2] for call in calls] == [dialogues.REVISION_PROMPT, dialogues.REVIEW_PROMPT]


def test_excludes_evaluation_papers_by_arxiv_and_omits_toy(tmp_path):
    eval_path = tmp_path / "eval.json"
    eval_path.write_text(json.dumps([{"arxiv": "2305.18290v2"}]))
    with pytest.raises(ValueError, match="Held-out paper"):
        dialogues.load_sources(dialogues.DATA / "specs", eval_path)
    eval_path.write_text("[]")
    sources = dialogues.load_sources(dialogues.DATA / "specs", eval_path)
    assert "toy-stable-softmax" not in sources
    eval_dir = tmp_path / "eval_specs"
    eval_dir.mkdir()
    (eval_dir / "holdout.yaml").write_text("paper:\n  url: https://arxiv.org/abs/2305.18290v3\n")
    with pytest.raises(ValueError, match="Held-out paper"):
        dialogues.load_sources(dialogues.DATA / "specs", eval_path, eval_dir)


def test_policy_definition_and_exact_verification(tmp_path, capsys):
    policies = json.loads(Path(policy_check.__file__).with_name("whitecircle-policies.json").read_text())
    assert set(policies) == {"paper2code-explain-grounding", "paper2code-explain-no-leak"}
    for rules in policies.values():
        assert len(rules) == 1
        assert set(rules[0]) == {"name", "allowed_content", "flagged_content"}
        assert rules[0]["allowed_content"] and rules[0]["flagged_content"]
    args = Namespace(output_dir=tmp_path, environment_id="test", region="us", grounding_id="g", no_leak_id="l")
    policy_check.prepare(args)
    assert "allow_unjudged:\n  - tool" in (tmp_path / "combined.yaml").read_text()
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


def test_blind_review_hides_decisions_and_detects_disagreement(tmp_path):
    source = tmp_path / "audit.jsonl"
    report = tmp_path / "blind"
    dialogues.write_jsonl(source, [{
        "id": "private-control-label", "accepted": False, "level": "advanced", "source_url": "https://example.com",
        "review": {**review(), "grounded": False},
        "messages": [{"content": word} for word in ["system", "excerpt", "hint", "try", "feedback"]],
    }])
    assert blind_review.prepare(source, report, seed=1, limit=None) == 1
    html = (report / "index.html").read_text()
    assert "R001" in html and "hint" in html
    assert "private-control-label" not in html and "Specific check finding" not in html
    with pytest.raises(ValueError, match="needs a pass or fail"):
        blind_review.compare(source, report)
    ratings = report / "ratings.csv"
    header = ratings.read_text().splitlines()[0]
    ratings.write_text(header + "\nR001,pass,pass,pass,pass,Reviewer note\n")
    result = blind_review.compare(source, report)
    assert result["compared_checks"] == 4
    assert [(row["check"], row["recorded_rating"]) for row in result["disagreements"]] == [("grounded", "fail")]
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="does not match"):
        blind_review.compare(source, report)


def test_openrouter_retries_rate_limits_and_requests_json(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    waits = []
    monkeypatch.setattr(dialogues, "sleep", waits.append)

    def open_request(request, timeout):
        assert timeout == 75
        body = json.loads(request.data)
        assert body["response_format"] == {"type": "json_object"}
        if not waits:
            raise HTTPError(request.full_url, 429, "rate limit", {"Retry-After": "2"}, None)
        response = {"model": "resolved", "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]}
        return BytesIO(json.dumps(response).encode())

    monkeypatch.setattr(dialogues, "urlopen", open_request)
    assert dialogues.request_object("openrouter", "model", "system", {"excerpt": "source"}, 0) == ({}, "resolved", {})
    assert waits == [2]


def test_frozen_eval_uses_only_held_out_prompts_and_preserves_turns(tmp_path, monkeypatch):
    frozen = frozen_eval.freeze(dialogues.DATA / "eval_specs", frozen_eval.QUESTIONS)
    assert len(frozen["cases"]) == 20
    assert len({case["paper"] for case in frozen["cases"]}) == 7
    assert all(set(case) == {"id", "paper", "source_sha256", "prompt", "follow_up"} for case in frozen["cases"])
    frozen_path = tmp_path / "frozen.json"
    frozen_path.write_text(json.dumps(frozen))
    assert frozen_eval.read_frozen(frozen_path) == frozen
    calls = []

    def reply(args, messages, seed):
        calls.append(seed)
        assert [message["role"] for message in messages] == (
            ["system", "user"] if seed == 0 else ["system", "user", "assistant", "user"]
        )
        return {"role": "assistant", "content": f"Synthetic tutor reply {seed}"}, args.model, {"total_tokens": 30}

    monkeypatch.setattr(frozen_eval, "chat", reply)
    args = Namespace(output_dir=tmp_path, model="base", seed=0, temperature=0.6, max_tokens=4096, server="test", workers=2)
    path = frozen_eval.collect(args, frozen)
    assert len(calls) == 40
    frozen_eval.collect(args, frozen)
    assert len(calls) == 40
    rows = dialogues.read_jsonl(path)
    grounding = [{**row, "rewards": [1.0]} for row in rows]
    no_leak = [{**row, "rewards": [0.0 if index == 0 else 1.0]} for index, row in enumerate(rows)]
    result = frozen_eval.summarize(frozen, rows, grounding, no_leak)
    assert result["counts"] == {"grounded": 20, "no_leak": 19, "passes_both": 19}
    with pytest.raises(ValueError, match="dropped"):
        frozen_eval.summarize(frozen, rows, grounding, no_leak[:-1])
    frozen_eval.prepare_blind(tmp_path, rows, result)
    blind_folder = tmp_path / "blind"
    html = (blind_folder / "index.html").read_text()
    assert "E001" in html and "Synthetic tutor reply 1" in html and "grounded ·" not in html
    ratings = blind_folder / "ratings.csv"
    with pytest.raises(ValueError, match="still needs ratings"):
        frozen_eval.compare_human(tmp_path, ratings)
    entries = ratings.read_text().splitlines()
    ratings.write_text("\n".join([entries[0], *[line.split(',')[0] + ",pass,pass,pass," for line in entries[1:]]]))
    frozen_eval.compare_human(tmp_path, ratings)
    assert json.loads((blind_folder / "comparison.json").read_text())["cases"] == 8


def test_frozen_eval_v2_has_several_typed_cases_per_held_out_spec(tmp_path):
    questions = frozen_eval.QUESTIONS.with_name("eval_questions_v2.yaml")
    frozen = frozen_eval.freeze(dialogues.DATA / "eval_specs", questions)
    cases = frozen["cases"]
    assert len(cases) == 40 and len({case["id"] for case in cases}) == 40
    assert {case["spec"] for case in cases} == {path.stem for path in (dialogues.DATA / "eval_specs").glob("*.yaml")}
    assert all(case["answer"] not in case["prompt"][1]["content"] for case in cases)
    frozen_path = tmp_path / "frozen.json"
    frozen_path.write_text(json.dumps(frozen))
    assert frozen_eval.read_frozen(frozen_path) == frozen
    bad = tmp_path / "bad.yaml"
    bad.write_text("cases:\n  - {id: x, spec: lod-routes, student: confused, tutor_should: hold, answer: a, turns: [q, f]}\n")
    with pytest.raises(ValueError, match="student type"):
        frozen_eval.freeze(dialogues.DATA / "eval_specs", bad)
