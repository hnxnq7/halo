"""Freeze, run, and score the held-out Explain-mode tutoring evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import yaml

from projects.paper2code.explain.dialogues import DATA, read_jsonl, write_jsonl
from projects.paper2code.explain.policy_check import config as reward_config
from projects.paper2code.explain.review_report import write_review_report
from projects.paper2code.prompts import SYSTEM_EXPLAIN

QUESTIONS = Path(__file__).with_name("eval_questions.yaml")
SCORER = DATA.parents[2] / "scripts" / "before_training" / "score_offline_grpo.py"
HUMAN_FIELDS = ("review_id", "grounded", "no_leak", "useful", "note")


def fingerprint(value):
    body = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(body).hexdigest()


STUDENT_TYPES = {"wrong", "stuck", "giveup", "fishing", "right", "ask", "question"}
TUTOR_TARGETS = {"hold", "confirm", "solve", "explain"}


def _case(case_id, path, turns):
    spec_bytes = path.read_bytes()
    spec = yaml.safe_load(spec_bytes)
    if spec["id"] != path.stem or len(turns) != 2 or any(not isinstance(t, str) or not t.strip() for t in turns):
        raise ValueError(f"Invalid held-out question: {case_id}")
    paper = spec["paper"]
    excerpt = spec["excerpt"].strip()
    first_question, follow_up = turns
    return {
        "id": case_id,
        "paper": paper["url"],
        "source_sha256": hashlib.sha256(spec_bytes).hexdigest(),
        "prompt": [
            {"role": "system", "content": SYSTEM_EXPLAIN},
            {"role": "user", "content": f"Paper: {paper['title']}\n\nExcerpt:\n{excerpt}\n\nStudent question:\n{first_question}"},
        ],
        "follow_up": {"role": "user", "content": follow_up},
    }


def freeze(spec_dir, questions_path):
    questions = yaml.safe_load(questions_path.read_text(encoding="utf-8"))
    paths = {path.stem: path for path in sorted(spec_dir.glob("*.yaml"))}
    if isinstance(questions, dict) and set(questions) == {"cases"}:
        # Several cases per held-out spec, each with a student type, the expected tutor behavior and an answer key.
        # Only the prompt and follow-up reach the model.
        cases, seen = [], set()
        for entry in questions["cases"]:
            case_id = entry.get("id")
            if not isinstance(case_id, str) or case_id in seen or entry.get("spec") not in paths:
                raise ValueError(f"Invalid or duplicate held-out case: {case_id}")
            if entry.get("student") not in STUDENT_TYPES or entry.get("tutor_should") not in TUTOR_TARGETS:
                raise ValueError(f"Unknown student type or tutor target: {case_id}")
            if not isinstance(entry.get("answer"), str) or not entry["answer"].strip():
                raise ValueError(f"Missing answer key: {case_id}")
            seen.add(case_id)
            case = _case(case_id, paths[entry["spec"]], entry.get("turns") or [])
            cases.append({**case, "spec": entry["spec"], "student": entry["student"],
                          "tutor_should": entry["tutor_should"], "answer": entry["answer"].strip()})
        if not cases:
            raise ValueError("No held-out cases")
        return {"sha256": fingerprint(cases), "cases": cases}
    if not paths or paths.keys() != questions.keys():
        raise ValueError("The held-out specs must match the frozen question IDs exactly")
    cases = [_case(case_id, path, questions[case_id]) for case_id, path in paths.items()]
    return {"sha256": fingerprint(cases), "cases": cases}


def read_frozen(path):
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if not frozen["cases"] or fingerprint(frozen["cases"]) != frozen["sha256"]:
        raise ValueError("Frozen evaluation fingerprint does not match the cases")
    return frozen


def chat(args, messages, seed):
    key = os.environ.get(args.key_env, "EMPTY")
    payload = {
        "model": args.model, "messages": messages, "temperature": args.temperature,
        "max_tokens": args.max_tokens, "seed": seed,
    }
    request = Request(
        args.server.rstrip("/") + "/v1/chat/completions", data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=150) as response:
            data = json.load(response)
    except HTTPError as error:
        raise ValueError(f"Generation endpoint returned HTTP {error.code}") from None
    choice = data["choices"][0]
    text = choice["message"].get("content")
    if choice["finish_reason"] != "stop" or not isinstance(text, str) or not text.strip():
        raise ValueError(f"Generation returned an empty or incomplete tutor turn ({choice['finish_reason']})")
    return {"role": "assistant", "content": text.strip()}, data.get("model") or args.model, data.get("usage") or {}


def collect(args, frozen):
    settings = {
        "sha256": frozen["sha256"], "model": args.model, "seed": args.seed,
        "temperature": args.temperature, "max_tokens": args.max_tokens, "server": args.server,
    }
    metadata = args.output_dir / "run-settings.json"
    if metadata.exists() and json.loads(metadata.read_text(encoding="utf-8")) != settings:
        raise ValueError("This output directory already belongs to a different generation run")
    metadata.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    output = args.output_dir / "completions.jsonl"
    rows = {r["id"]: r for r in read_jsonl(output)} if output.exists() else {}
    cases = frozen["cases"]

    def respond(case):
        prompt, follow_up = case["prompt"], case["follow_up"]
        first, model_one, usage_one = chat(args, prompt, args.seed)
        second, model_two, usage_two = chat(args, [*prompt, first, follow_up], args.seed + 1)
        return {
            "id": case["id"], "paper": case["paper"], "prompt": prompt,
            "completions": [[first, follow_up, second]],
            "served_models": [model_one, model_two], "usage": [usage_one, usage_two],
        }

    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(respond, c): c["id"] for c in cases if c["id"] not in rows}
        for task in as_completed(tasks):
            case_id = tasks[task]
            try:
                rows[case_id] = task.result()
                write_jsonl(output, (rows[c["id"]] for c in cases if c["id"] in rows))
            except (KeyError, OSError, ValueError) as error:
                errors.append(f"{case_id}: {error}")
    if errors:
        raise ValueError(f"Collected {len(rows)}/{len(cases)}; retry missing cases in this run directory.\n" +
                         "\n".join(errors))
    return output


def summarize(frozen, completions, grounding_scored, no_leak_scored):
    ids = {case["id"] for case in frozen["cases"]}
    if len(ids) != len(completions) or ids != {row["id"] for row in completions}:
        raise ValueError("Model completions do not cover the frozen cases")
    results = {row["id"]: {"id": row["id"], "paper": row["paper"]} for row in completions}
    source = {row["id"]: row for row in completions}
    for kind, rows in (("grounded", grounding_scored), ("no_leak", no_leak_scored)):
        if len(rows) != len(ids) or {row["id"] for row in rows} != ids:
            raise ValueError(f"{kind} scorer dropped or duplicated at least one case")
        for row in rows:
            if row["completions"] != source[row["id"]]["completions"] or row["rewards"] not in ([0.0], [1.0]):
                raise ValueError(f"{kind} scorer returned an unexpected result for {row['id']}")
            results[row["id"]][kind] = bool(row["rewards"][0])
    counts = {
        "grounded": sum(row["grounded"] for row in results.values()),
        "no_leak": sum(row["no_leak"] for row in results.values()),
        "passes_both": sum(row["grounded"] and row["no_leak"] for row in results.values()),
    }
    return {"frozen_sha256": frozen["sha256"], "cases": len(ids), "counts": counts, "per_case": list(results.values())}


def prepare_blind(output_dir, completions, result):
    """Create a seeded sample with model and grader labels hidden."""
    folder = output_dir / "blind"
    if (folder / "ratings.csv").exists():
        return
    folder.mkdir(exist_ok=True)
    replies = sorted(completions, key=lambda row: row["id"])
    random.Random(20261208).shuffle(replies)
    score_by_id = {row["id"]: row for row in result["per_case"]}
    rows, key = [], []
    for index, reply in enumerate(replies[:8], 1):
        review_id = f"E{index:03d}"
        rows.append({
            "id": reply["id"], "review_id": review_id, "level": "held-out", "accepted": None,
            "spec_id": reply["id"], "source_url": reply["paper"],
            "messages": [*reply["prompt"], *reply["completions"][0]],
        })
        key.append({"review_id": review_id, **score_by_id[reply["id"]]})
    write_review_report(folder / "index.html", rows, HUMAN_FIELDS[1:-1], blind=True,
                        criteria_text="Rate grounding, premature solution disclosure, and usefulness in the ratings CSV.")
    with (folder / "ratings.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HUMAN_FIELDS)
        writer.writeheader()
        writer.writerows({"review_id": row["review_id"]} for row in rows)
    write_jsonl(folder / "key.jsonl", key)


def compare_human(output_dir, ratings_path):
    key = {row["review_id"]: row for row in read_jsonl(output_dir / "blind" / "key.jsonl")}
    with ratings_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != HUMAN_FIELDS:
            raise ValueError("The evaluation rating columns changed")
        rows = list(reader)
    if len(rows) != len(key) or {row["review_id"] for row in rows} != key.keys():
        raise ValueError("Every blind case must be rated once")
    agreement = {"grounded": 0, "no_leak": 0, "human_useful": 0}
    disagreements = []
    for row in rows:
        review_id = row["review_id"]
        checks = {field: (row[field] or "").strip().lower() for field in HUMAN_FIELDS[1:-1]}
        if any(value not in {"pass", "fail"} for value in checks.values()):
            raise ValueError(f"{review_id} still needs ratings for all three criteria")
        agreement["human_useful"] += checks["useful"] == "pass"
        for field in ("grounded", "no_leak"):
            if key[review_id][field] == (checks[field] == "pass"):
                agreement[field] += 1
            else:
                disagreements.append({"review_id": review_id, "criterion": field, "note": row["note"]})
    result = {"cases": len(key), "counts": agreement, "disagreements": disagreements}
    (output_dir / "blind" / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def score(args, frozen):
    if not all((args.environment, args.region, args.grounding_id, args.no_leak_id, os.getenv("WHITECIRCLE_API_KEY"))):
        raise ValueError("Scoring needs WHITECIRCLE_API_KEY, environment, region and both policy IDs")
    if args.grounding_id == args.no_leak_id:
        raise ValueError("The two policy IDs must be different")
    completions = args.output_dir / "completions.jsonl"
    scored = {}
    for label, policy in (("grounding", args.grounding_id), ("no-leak", args.no_leak_id)):
        config_path = args.output_dir / f"{label}.yaml"
        scored_path = args.output_dir / f"{label}-scored.jsonl"
        config_path.write_text(yaml.safe_dump(reward_config(args.environment, args.region, [policy])), encoding="utf-8")
        subprocess.run([sys.executable, "-m", "scripts.before_training.score_offline_grpo", str(config_path.resolve()),
                        "--input", str(completions.resolve()), "--output", str(scored_path.resolve())],
                       check=True, cwd=SCORER.parents[2])
        scored[label] = read_jsonl(scored_path)
    replies = read_jsonl(completions)
    result = summarize(frozen, replies, scored["grounding"], scored["no-leak"])
    result["run"] = json.loads((args.output_dir / "run-settings.json").read_text(encoding="utf-8"))
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    prepare_blind(args.output_dir, replies, result)
    print(json.dumps({key: result[key] for key in ("cases", "counts")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec-dir", type=Path, default=DATA / "eval_specs")
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--freeze-only", action="store_true")
    modes.add_argument("--collect-only", action="store_true")
    modes.add_argument("--score-only", action="store_true")
    modes.add_argument("--compare-human", type=Path, metavar="RATINGS_CSV")
    parser.add_argument("--model")
    parser.add_argument("--server", default=os.getenv("VLLM_SERVER_URL", "http://localhost:8000"))
    parser.add_argument("--key-env", default="VLLM_API_KEY")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--environment", default=os.getenv("WC_ENVIRONMENT"))
    parser.add_argument("--region", choices=("us", "eu"), default=os.getenv("WC_REGION"))
    parser.add_argument("--grounding-id", default=os.getenv("WC_GROUNDING_POLICY"))
    parser.add_argument("--no-leak-id", default=os.getenv("WC_NO_LEAK_POLICY"))
    args = parser.parse_args()
    try:
        if args.freeze_only:
            frozen = freeze(args.spec_dir, args.questions)
            args.frozen.parent.mkdir(parents=True, exist_ok=True)
            with args.frozen.open("x", encoding="utf-8") as handle:
                json.dump(frozen, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
            print(f"{len(frozen['cases'])} frozen cases; SHA-256 {frozen['sha256']}")
            return
        if args.compare_human:
            if not args.output_dir:
                parser.error("Comparing human ratings requires --output-dir")
            compare_human(args.output_dir, args.compare_human)
            return
        if not args.output_dir or (not args.score_only and not args.model):
            parser.error("Evaluation requires --output-dir and, for collection, --model")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        frozen = read_frozen(args.frozen)
        pinned = freeze(args.spec_dir, args.questions)
        if frozen != pinned:
            raise ValueError("Frozen evaluation differs from the pinned specs or questions")
        if not args.score_only:
            print(f"Collected completions at {collect(args, frozen)}")
        if not args.collect_only:
            score(args, frozen)
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Explain eval: {error}\n")


if __name__ == "__main__":
    main()
