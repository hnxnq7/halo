"""Prepare blind quality checks and compare independent ratings with recorded decisions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from projects.paper2code.explain.dialogues import CHECKS, read_jsonl, write_jsonl
from projects.paper2code.explain.review_report import write_review_report

RATINGS_FIELDS = ("review_id", *CHECKS, "note")


def audit_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(audit_path, output_dir, seed, limit):
    rows = sorted(read_jsonl(audit_path), key=lambda row: row["id"])
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Expected unique candidate IDs in a nonempty audit")
    if limit is not None and not 1 <= limit <= len(rows):
        raise ValueError("Limit must be between one and the number of candidates")
    if (output_dir / "ratings.csv").exists():
        raise ValueError("The output folder already contains a ratings sheet")
    random.Random(seed).shuffle(rows)
    sample = [{**row, "review_id": f"R{number:03d}"} for number, row in enumerate(rows[:limit], 1)]
    output_dir.mkdir(parents=True, exist_ok=True)
    write_review_report(output_dir / "index.html", sample, CHECKS, blind=True)
    with (output_dir / "ratings.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RATINGS_FIELDS)
        writer.writeheader()
        writer.writerows({"review_id": row["review_id"]} for row in sample)
    digest = audit_digest(audit_path)
    write_jsonl(output_dir / "key.jsonl", ({
        "review_id": row["review_id"], "id": row["id"], "audit_sha256": digest, "seed": seed,
    } for row in sample))
    return len(sample)


def compare(audit_path, output_dir):
    decisions = {row["id"]: row for row in read_jsonl(audit_path)}
    key = {row["review_id"]: row for row in read_jsonl(output_dir / "key.jsonl")}
    digest = audit_digest(audit_path)
    if not key or any(entry["audit_sha256"] != digest for entry in key.values()):
        raise ValueError("Review key does not match this audit file")
    with (output_dir / "ratings.csv").open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != RATINGS_FIELDS:
            raise ValueError("The ratings header changed")
        ratings = list(reader)
    if len(ratings) != len(key) or {row["review_id"] for row in ratings} != key.keys():
        raise ValueError("A review ID was duplicated, changed, or omitted")
    disagreements = []
    for rating in ratings:
        row_id = rating["review_id"]
        decision = decisions[key[row_id]["id"]]
        for check in CHECKS:
            value = (rating.get(check) or "").strip().lower()
            if value not in {"pass", "fail"}:
                raise ValueError(f"{row_id} needs a pass or fail rating for {check}")
            if (value == "pass") != decision["review"][check]:
                disagreements.append({
                    "review_id": row_id, "candidate_id": decision["id"], "check": check,
                    "independent_rating": value, "recorded_rating": "pass" if decision["review"][check] else "fail",
                    "recorded_reason": decision["review"]["reason"], "independent_note": rating["note"],
                })
    result = {"rows": len(ratings), "compared_checks": len(ratings) * len(CHECKS), "disagreements": disagreements}
    (output_dir / "comparison.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "compare"))
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            count = prepare(args.audit, args.output_dir, args.seed, args.limit)
            print(f"Prepared {count} blind reviews in {args.output_dir}")
        else:
            result = compare(args.audit, args.output_dir)
            print(f"Compared {result['compared_checks']} checks with {len(result['disagreements'])} disagreements")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Blind review: {error}\n")


if __name__ == "__main__":
    main()
