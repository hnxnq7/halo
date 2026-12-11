"""Re-score stored responses (results/evals/*.jsonl) with the current harness and report any verdict that changes.

    python3 projects/paper2code/results/rescore.py --models inkling-2-mini-base sft-rft2 sft-mix1
Items rebuild deterministically from their seed, so no GPU is needed.
"""
import argparse
import concurrent.futures as cf
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.sandbox import run_candidate  # noqa: E402
from pipeline.build_item import build  # noqa: E402
from prompts import extract_code  # noqa: E402

FOLDERS = {"eval": "data/eval_specs", "test": "data/test_specs"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    specs = {split: {p.stem: yaml.safe_load(p.read_text()) for p in (ROOT / f).glob("*.yaml")} for split, f in FOLDERS.items()}
    jobs = []
    for f in sorted((ROOT / "results/evals").glob("*.jsonl")):
        m = re.fullmatch(r"(.+)-(eval|test)-seed(\d+)\.jsonl", f.name)
        if not m or m.group(1) not in a.models:
            continue
        for line in f.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                jobs.append((m.group(1), m.group(2), int(m.group(3)), r))

    def one(job):
        model, split, seed, r = job
        if not r.get("response"):
            return job, r["pass"], False
        res = run_candidate(extract_code(r["response"]), build(specs[split][r["id"].split("@")[0]], seed=seed))
        return job, r["pass"], res.all_passed

    changed, n = [], 0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for (model, split, seed, r), old, new in ex.map(one, jobs):
            n += 1
            if old != new:
                changed.append(f"{model} {split} seed {seed} {r['id']}: stored {old}, now {new}")
    print(f"{n} stored responses re-scored; {len(changed)} verdicts changed")
    print("\n".join(changed))


if __name__ == "__main__":
    main()
