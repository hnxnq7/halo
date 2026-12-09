"""Build an SFT file from scored sample groups (launch/grpo.py's grpo_all.jsonl), preferring short correct answers and
giving hard prompts more rows.

For every prompt, the completions that pass every hidden test are sorted by length (reasoning plus answer). A prompt
whose pass rate is at most --hard-rate contributes its --hard-rows shortest distinct correct completions; any other
prompt contributes its shortest one. Shorter reasoning leaves fewer answers cut off by the token budget, and the
hard prompts carry most of what the model does not already do.

    python3 select_rft.py --inputs base-samples/grpo_all.jsonl rft-samples/grpo_all.jsonl --output sft-short.jsonl
"""
import argparse
import json
from pathlib import Path


def length(completion: list[dict]) -> int:
    msg = completion[0]
    return len(msg.get("reasoning_content") or "") + len(msg["content"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--hard-rate", type=float, default=0.5)
    ap.add_argument("--hard-rows", type=int, default=4)
    ap.add_argument("--max-chars", type=int, default=20000)
    args = ap.parse_args()
    groups = [json.loads(line) for path in args.inputs for line in Path(path).read_text().splitlines() if line.strip()]
    rows, hard = [], 0
    for group in groups:
        passing = sorted((c for c, r in zip(group["completions"], group["rewards"]) if r == 1.0), key=length)
        if not passing:
            continue
        is_hard = len(passing) / len(group["rewards"]) <= args.hard_rate
        hard += is_hard
        cap, seen = (args.hard_rows if is_hard else 1), set()
        for completion in passing:
            if completion[0]["content"] in seen or length(completion) >= args.max_chars:
                continue
            seen.add(completion[0]["content"])
            rows.append({"messages": group["prompt"] + completion, "source": f"rft-short:{group['spec']}"})
            if len(seen) == cap:
                break
    Path(args.output).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"{len(groups)} groups, {hard} hard; wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
