"""Check a spec before it becomes data: the authors' reference must pass its own tests on several seeds.

  python pipeline/validate_spec.py data/specs/*.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.sandbox import run_candidate  # noqa: E402
from pipeline.build_item import build  # noqa: E402


def validate(spec: dict, seeds: tuple[int, ...] = (0, 1, 2)) -> list[str]:
    """Return a list of problems; empty means the spec is usable."""
    problems = []
    for seed in seeds:
        item = build(spec, seed=seed)
        r = run_candidate(spec["reference"], item)
        if not r.all_passed:
            problems.append(f"seed {seed}: reference passed {r.passed}/{r.total} ({r.error or r.details})")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+")
    a = ap.parse_args()
    bad = 0
    for path in a.specs:
        problems = validate(yaml.safe_load(Path(path).read_text()))
        print(("FAIL " if problems else "ok   ") + path)
        for p in problems:
            print("     " + p[:300])
        bad += bool(problems)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
