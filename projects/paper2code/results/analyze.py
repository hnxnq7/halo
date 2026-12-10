"""Per-item comparison of two models on the held-out set, from the per-item results in results/evals/.

    python3 projects/paper2code/results/analyze.py --base inkling-2-mini-base --model sft-rft2

Prints, per item, how many seeds pass for each model, the items that move, a failure breakdown (no answer: the
completion ran out of tokens before leaving the reasoning channel; wrong: code that fails a hidden test) and a paired
bootstrap over items of the gain in items passed per seed.
"""
import argparse
import collections
import json
import random
from pathlib import Path

EVALS = Path(__file__).resolve().parent / "evals"


def load(name: str, split: str = "eval") -> dict[str, list[dict]]:
    by_item = collections.defaultdict(list)
    files = sorted(EVALS.glob(f"{name}-{split}-seed*.jsonl"))
    if not files:
        raise SystemExit(f"no results for {name} in {EVALS}")
    for path in files:
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                by_item[row["id"].split("@")[0]].append(row)
    return by_item


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="inkling-2-mini-base")
    ap.add_argument("--model", default="sft-rft2")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--split", choices=["eval", "test"], default="eval")
    args = ap.parse_args()
    base, model = load(args.base, args.split), load(args.model, args.split)
    items = sorted(base)
    seeds = len(base[items[0]])

    print(f"{'item':34s} {args.base:>22s} {args.model:>22s}")
    diffs, up, down = [], 0, 0
    for item in items:
        b = sum(r["pass"] for r in base[item])
        m = sum(r["pass"] for r in model[item])
        diffs.append((m - b) / seeds)
        up += m > b
        down += m < b
        mark = "  +" if m > b else ("  -" if m < b else "")
        print(f"{item:34s} {b:>20d}/{seeds} {m:>20d}/{seeds}{mark}")
    print(f"\nitems that improve: {up}, get worse: {down}, unchanged: {len(items) - up - down}")

    for name, results in ((args.base, base), (args.model, model)):
        rows = [r for item in items for r in results[item]]
        no_answer = sum(r["response"] is None for r in rows)
        wrong = sum((not r["pass"]) and r["response"] is not None for r in rows)
        print(f"{name}: {len(rows)} answers, {no_answer} without an answer, {wrong} wrong code")

    rng = random.Random(0)
    gain = sum(diffs)
    boots = sorted(sum(rng.choice(diffs) for _ in diffs) for _ in range(args.bootstrap))
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]
    print(f"gain in items passed per seed: {gain:+.2f} (paired bootstrap over items, 95% interval {lo:+.2f} to {hi:+.2f})")


if __name__ == "__main__":
    main()
