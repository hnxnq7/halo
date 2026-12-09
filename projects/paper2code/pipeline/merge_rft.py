"""Concatenate rejection-sampled SFT files (launch/grpo.py's rft.jsonl) into one training file, and report per source.

sft-rft2 was trained on the base model's rows followed by sft-rft's:
    python3 merge_rft.py --inputs /mnt/halo/data/base-samples/rft.jsonl /mnt/halo/data/rft-samples/rft.jsonl \
        --output /mnt/halo/data/sft-rft2/sft.jsonl
"""
import argparse
import collections
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    rows, seen = [], set()
    for path in args.inputs:
        batch = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        texts = [r["messages"][-1]["content"] for r in batch]
        repeats = sum(t in seen for t in texts)
        seen.update(texts)
        per_spec = collections.Counter(r["source"] for r in batch)
        print(f"{path}: {len(batch)} rows over {len(per_spec)} specs; {repeats} answers already in an earlier input")
        rows += batch
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
