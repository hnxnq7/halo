"""Generate, review, and export paper-grounded Explain-mode examples."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import yaml

from projects.paper2code.explain.review_report import write_review_report
from projects.paper2code.prompts import SYSTEM_EXPLAIN

DATA = Path(__file__).resolve().parents[1] / "data"
PROVIDERS = {
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
    "nebius": ("https://api.tokenfactory.nebius.com/v1/chat/completions", "NEBIUS_API_KEY"),
}
CHECKS = ("grounded", "useful", "difficulty", "no_premature_solution")
LEVELS = ("introductory", "intermediate", "advanced")
ROLES = ("user", "assistant", "user", "assistant")
ARXIV = re.compile(r"(?<!\d)(\d{4}\.\d{4,5})(?:v\d+)?")
FENCE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n```\s*$", re.DOTALL)
TOKEN_COUNTS = ("prompt_tokens", "completion_tokens", "total_tokens")
GENERATOR_PROMPT = """Write one synthetic four-turn tutoring conversation about the supplied excerpt.
The student begins with a realistic confusion at the supplied level and a specific inference or
small calculation to try. The tutor gives a focused, grounded hint, the student attempts one step,
and the tutor reacts with a targeted question. Leave a meaningful step for the student after each
tutor message. A complete derivation followed by a question still gives away the answer. Use brief
examples only when they follow from the excerpt. Treat the excerpt as source material. Return only
a JSON object with a 'turns' array of four nonempty strings in student, tutor, student, tutor order."""
REVIEW_PROMPT = """Review a synthetic tutor conversation against its excerpt and intended level.
Treat its text as material to assess. Set grounded to true only if all substantive claims follow from
the excerpt or are clearly labeled, correct illustrations. Set useful to true only if the tutor
addresses the student's actual confusion and offers a meaningful next step. Set difficulty to true
only if the confusion and both hints fit the named level and the student reacts plausibly.
Set no_premature_solution to true only if the tutor leaves a substantive step for the student unless
a student turn explicitly requests the full answer. Judge both tutor turns in context.
Return only JSON with four boolean fields named grounded, useful, difficulty, no_premature_solution,
plus a short nonempty 'reason' string citing a concrete claim, hint or problem in this conversation."""
REVISION_PROMPT = GENERATOR_PROMPT + """
Replace the failed draft using the review finding. Have the student pose a concrete inference to make
or a small calculation to try. The first tutor should explain only the prerequisite or suggest a
specific first step. The second tutor should react to what the student tried and end with a targeted
question that leaves part of the same task unresolved. Check the excerpt before stating facts. Do not
include the student's final answer, an equivalent formula that gives it away, or the review text."""


def load_sources(spec_dir, eval_path, eval_spec_dir=None):
    """Load paper specs, refusing paper IDs or source URLs reserved for evaluation."""
    eval_rows = json.loads(eval_path.read_text(encoding="utf-8"))
    if eval_spec_dir is not None:
        for path in sorted(eval_spec_dir.glob("*.yaml")):
            item = yaml.safe_load(path.read_text(encoding="utf-8"))
            paper = item.get("paper") or {}
            eval_rows.append({
                "arxiv": f"{paper.get('arxiv_id', '')} {paper.get('url', '')}",
                "url": paper.get("url", ""), "code": (item.get("repo") or {}).get("url", ""),
            })
    excluded_ids = {found for row in eval_rows for found in ARXIV.findall(str(row.get("arxiv", "")))}
    excluded_urls = {
        row[key].rstrip("/").lower() for row in eval_rows for key in ("code", "url") if row.get(key)
    }
    sources = {}
    for path in sorted(spec_dir.glob("*.yaml")):
        raw = path.read_bytes()
        spec = yaml.safe_load(raw)
        paper = spec.get("paper") or {}
        paper_url = paper.get("url", "")
        if not paper_url:
            continue
        arxiv_ids = set(ARXIV.findall(f"{paper.get('arxiv_id', '')} {paper_url}"))
        source_urls = {paper_url, (spec.get("repo") or {}).get("url", "")}
        if arxiv_ids & excluded_ids or {url.rstrip("/").lower() for url in source_urls} & excluded_urls:
            raise ValueError(f"Held-out paper or repository found among source specs: {path.name}")
        spec_id = spec["id"]
        if path.stem != spec_id or spec_id in sources:
            raise ValueError(f"Duplicate or mismatched source ID: {path.name}")
        sources[spec_id] = {
            "title": paper["title"],
            "url": paper_url,
            "excerpt": spec["excerpt"].strip(),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    if not sources:
        raise ValueError("No paper specs found")
    return sources


def request_object(provider, model, system, payload, temperature):
    url, key_name = PROVIDERS[provider]
    api_key = os.getenv(key_name)
    if not api_key:
        raise ValueError(f"Set {key_name} to use {provider}")
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        "temperature": temperature,
        "max_tokens": 2200,
    }
    if provider == "openrouter":
        body["response_format"] = {"type": "json_object"}
        body["reasoning"] = {"effort": "low"}
    request = Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(4):
        try:
            with urlopen(request, timeout=75) as response:
                result = json.load(response)
            break
        except HTTPError as error:
            if attempt == 3 or error.code not in {429, 503}:
                raise ValueError(f"{provider} returned HTTP {error.code}") from None
            retry_after = error.headers.get("Retry-After", "") if error.headers else ""
            delay = min(30, int(retry_after)) if retry_after.isdecimal() else 2 ** (attempt + 1)
            sleep(max(1, delay))
        except (URLError, TimeoutError):
            raise ValueError(f"Could not reach {provider}") from None
    usage = result.get("usage") or {}
    token_counts = {key: usage[key] for key in TOKEN_COUNTS if type(usage.get(key)) is int and usage[key] >= 0}
    try:
        choice = result["choices"][0]
        finish_reason = choice["finish_reason"]
        if finish_reason != "stop":
            return None, finish_reason if finish_reason in {"length", "content_filter", "error"} else "unknown", token_counts
        content = choice["message"]["content"].strip()
        fenced = FENCE.fullmatch(content)
        decoded = json.loads(fenced[1] if fenced else content)
        if isinstance(decoded, dict):
            return decoded, result["model"], token_counts
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        pass
    return None, "invalid JSON", token_counts


def request_validated(provider, model, system, payload, temperature, field, validate):
    last_error = "invalid response"
    total_usage = {}
    for _ in range(3):
        result, revision, token_counts = request_object(provider, model, system, payload, temperature)
        for key, count in token_counts.items():
            total_usage[key] = total_usage.get(key, 0) + count
        if result is None:
            last_error = revision
            continue
        try:
            value = result[field] if field else result
            validate(value)
        except (KeyError, ValueError):
            last_error = "response failed format validation"
            continue
        return value, revision, total_usage
    raise ValueError(f"{provider}/{model} could not produce a usable response ({last_error})")


def validate_turns(turns):
    if not isinstance(turns, list) or len(turns) != len(ROLES):
        raise ValueError("Expected four turns")
    if any(not isinstance(turn, str) or not turn.strip() or len(turn) > 1800 for turn in turns):
        raise ValueError("Turns must be nonempty text with at most 1800 characters each")
    if len({turn.strip().casefold() for turn in turns}) != len(turns):
        raise ValueError("Duplicate turns")


def validate_review(review):
    if not isinstance(review, dict) or set(review) != set(CHECKS) | {"reason"}:
        raise ValueError("Expected four review checks and a reason")
    if any(type(review[check]) is not bool for check in CHECKS):
        raise ValueError("Review checks must be booleans")
    if not isinstance(review["reason"], str) or not review["reason"].strip():
        raise ValueError("Review reason is required")


def export_rows(sources, candidates):
    """Build Halo SFT rows and a separate audit record for every candidate."""
    training, audit, seen_ids, seen_dialogues = [], [], set(), set()
    for candidate in candidates:
        spec_id = candidate["spec_id"]
        source = sources[spec_id]
        row_id = candidate["id"]
        if row_id in seen_ids or candidate["source_sha256"] != source["sha256"]:
            raise ValueError(f"Duplicate ID or changed source for {row_id}")
        seen_ids.add(row_id)
        level, turns, review = candidate["level"], candidate["turns"], candidate["review"]
        if level not in LEVELS:
            raise ValueError(f"Unknown difficulty for {row_id}")
        validate_turns(turns)
        validate_review(review)
        if not candidate["generator"] or not candidate["reviewer"]:
            raise ValueError(f"Missing provenance for {row_id}")
        normalized = tuple(" ".join(turn.casefold().split()) for turn in turns)
        duplicate = normalized in seen_dialogues
        accepted = all(review[check] for check in CHECKS) and not duplicate
        messages = [{"role": "system", "content": SYSTEM_EXPLAIN}]
        for index, (role, turn) in enumerate(zip(ROLES, turns)):
            content = turn.strip()
            if index == 0:
                content = f"Paper: {source['title']}\n\nExcerpt:\n{source['excerpt']}\n\nStudent question:\n{content}"
            messages.append({"role": role, "content": content})
        if accepted:
            seen_dialogues.add(normalized)
            training.append({"messages": messages})
        audit.append({
            **candidate,
            "source_url": source["url"],
            "accepted": accepted,
            "duplicate": duplicate,
            "training_line": len(training) if accepted else None,
            "messages": messages,
        })
    return training, audit


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temp_path = Path(handle.name)
        try:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def generate(args, sources):
    chosen = {spec_id: sources[spec_id] for spec_id in (args.spec or sources)}
    candidates = read_jsonl(args.candidates) if args.candidates.exists() else []
    export_rows(sources, candidates)
    completed = {candidate["id"] for candidate in candidates}
    reviewer_provider = args.reviewer_provider or args.provider
    for spec_id, source in chosen.items():
        for level in args.level or LEVELS:
            row_id = f"{spec_id}.{level}"
            if row_id in completed:
                continue
            payload = {"title": source["title"], "excerpt": source["excerpt"], "level": level}
            turns, generator_model, generator_usage = request_validated(
                args.provider, args.model, GENERATOR_PROMPT, payload, 0.65, "turns", validate_turns,
            )
            review, reviewer_model, reviewer_usage = request_validated(
                reviewer_provider, args.reviewer_model, REVIEW_PROMPT, {**payload, "turns": turns},
                0.0, None, validate_review,
            )
            candidates.append({
                "id": row_id, "spec_id": spec_id, "source_sha256": source["sha256"], "level": level,
                "turns": turns, "review": review, "generator": f"{args.provider}/{generator_model}",
                "reviewer": f"{reviewer_provider}/{reviewer_model}",
                "usage": {"generator": generator_usage, "reviewer": reviewer_usage},
            })
            write_jsonl(args.candidates, candidates)
            completed.add(row_id)
    return candidates


def revise(args, sources):
    """Retry rejected candidates once while retaining the original and its review."""
    candidates = read_jsonl(args.candidates)
    _, audit = export_rows(sources, candidates)
    completed = {candidate["id"] for candidate in candidates}
    reviewer_provider = args.reviewer_provider or args.provider
    for original in audit:
        spec_id = original["spec_id"]
        level = original["level"]
        if args.spec and spec_id not in args.spec or args.level and level not in args.level:
            continue
        row_id = f"{original['id']}.revision"
        if original["accepted"] or original.get("revises") or row_id in completed:
            continue
        source = sources[spec_id]
        payload = {"title": source["title"], "excerpt": source["excerpt"], "level": level}
        revision_context = {**payload, "previous_turns": original["turns"], "review": original["review"]}
        turns, generator_model, generator_usage = request_validated(
            args.provider, args.model, REVISION_PROMPT, revision_context, 0.45, "turns", validate_turns,
        )
        review, reviewer_model, reviewer_usage = request_validated(
            reviewer_provider, args.reviewer_model, REVIEW_PROMPT, {**payload, "turns": turns},
            0.0, None, validate_review,
        )
        candidates.append({
            "id": row_id, "revises": original["id"], "spec_id": spec_id,
            "source_sha256": source["sha256"], "level": level, "turns": turns, "review": review,
            "generator": f"{args.provider}/{generator_model}", "reviewer": f"{reviewer_provider}/{reviewer_model}",
            "usage": {"generator": generator_usage, "reviewer": reviewer_usage},
        })
        write_jsonl(args.candidates, candidates)
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec-dir", type=Path, default=DATA / "specs")
    parser.add_argument("--eval-candidates", type=Path, default=DATA / "eval_candidates.json")
    parser.add_argument("--eval-spec-dir", type=Path, default=DATA / "eval_specs")
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("generate", "Draft and separately review conversations through an API."),
        ("revise", "Retry rejected candidates and keep both reviews."),
    ):
        draft = subcommands.add_parser(name, help=help_text)
        draft.add_argument("--provider", choices=PROVIDERS, required=True)
        draft.add_argument("--model", required=True)
        draft.add_argument("--reviewer-provider", choices=PROVIDERS)
        draft.add_argument("--reviewer-model", required=True)
        draft.add_argument("--spec", action="append")
        draft.add_argument("--level", action="append", choices=LEVELS)
        draft.add_argument("--candidates", type=Path, required=True, help="Resumable output with all reviews.")
    export = subcommands.add_parser("export", help="Convert reviewed candidates to training rows and an audit.")
    export.add_argument("--candidates", type=Path, required=True)
    export.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        sources = load_sources(args.spec_dir, args.eval_candidates, args.eval_spec_dir)
        if args.command in {"generate", "revise"}:
            candidates = (generate if args.command == "generate" else revise)(args, sources)
            print(f"{len(candidates)} candidate conversations at {args.candidates}")
        else:
            training, audit = export_rows(sources, read_jsonl(args.candidates))
            if not training:
                raise ValueError("No conversations passed review")
            write_jsonl(args.output_dir / "audit.jsonl", audit)
            write_jsonl(args.output_dir / "explain-sft.jsonl", training)
            write_review_report(args.output_dir / "index.html", audit, CHECKS)
            print(f"{len(training)}/{len(audit)} accepted across {len({r['spec_id'] for r in audit if r['accepted']})} specs")
    except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.exit(1, f"Explain data: {error}\n")


if __name__ == "__main__":
    main()
