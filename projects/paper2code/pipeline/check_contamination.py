"""Report token n-gram overlap between each held-out spec (eval and test splits) and the training specs.

For every held-out spec, the fraction of its reference code's n-grams (whitespace-and-punctuation tokens) that also
occur anywhere in the training specs' references or solutions. Exits non-zero if any eval spec reaches --max.
"""
import argparse
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+\.?\d*|\S")


def ngrams(text, n):
    toks = TOKEN.findall(text)
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=13)
    ap.add_argument("--max", type=float, default=0.2)
    args = ap.parse_args()
    train = set()
    for p in sorted((ROOT / "data/specs").glob("*.yaml")):
        s = yaml.safe_load(p.read_text())
        train |= ngrams(s.get("reference", "") + "\n" + s.get("solution", ""), args.n)
    worst = 0.0
    for p in sorted([*(ROOT / "data/eval_specs").glob("*.yaml"), *(ROOT / "data/test_specs").glob("*.yaml")]):
        grams = ngrams(yaml.safe_load(p.read_text())["reference"], args.n)
        frac = len(grams & train) / max(len(grams), 1)
        worst = max(worst, frac)
        print(f"{frac:6.3f}  {p.parent.name}/{p.stem}")
    print(f"max overlap {worst:.3f} at n={args.n}")
    sys.exit(1 if worst >= args.max else 0)


if __name__ == "__main__":
    main()
