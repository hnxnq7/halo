"""Turn one (paper excerpt, reference function, input generator) into an implement-mode item.

The reference function is the authors' own code, pinned to a commit. We call it on generated inputs and
store the outputs as golden test cases, so the item never needs the reference code at eval time.

Usage:
  python pipeline/build_item.py spec.yaml -o data/items/<id>.json
  python pipeline/build_item.py spec.yaml --fresh-seed 1234   # fresh test cases from new random inputs

spec.yaml (one per function, in data/specs/; the reference is the authors' code at a pinned commit, and the
excerpt and docstring give no hints from that code):
  id: adam-update
  paper: {title: "...", arxiv_id: "...", url: "...", license: "..."}
  repo: {url: "...", commit: "<sha>", path: "src/optim.py", symbol: "adam_step"}
  excerpt: |            # the paper text (algorithm box / equation / paragraph) the model sees
    ...
  signature: "def adam_step(theta, grad, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):"
  docstring: "Return (theta, m, v) after one Adam step."   # interface only, no hints from the code
  entry_point: adam_step
  prelude: "import numpy as np"     # imports the candidate may rely on
  reference: |          # the authors' function, copied verbatim (or a thin wrapper around it)
    ...
  make_inputs: |        # def make_inputs(rng) -> {"args": [...], "kwargs": {...}}
    ...
  n_cases: 8
  rtol: 1.0e-5
  atol: 1.0e-6
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import yaml


def encode(v):
    try:
        import numpy as np
    except ImportError:
        np = None
    if np is not None and isinstance(v, np.ndarray):
        return {"__ndarray__": v.tolist(), "dtype": str(v.dtype)}
    if hasattr(v, "detach"):  # torch tensor: decoded back to a tensor, so torch code receives torch inputs
        t = v.detach().cpu()
        return {"__tensor__": t.tolist(), "dtype": str(t.dtype).removeprefix("torch.")}
    if np is not None and isinstance(v, np.generic):
        return v.item()
    if isinstance(v, dict):
        return {k: encode(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [encode(x) for x in v]
    return v


def materialize(v, ns: dict):
    """Turn {"__fn__": "lambda ..."} markers into callables (evaluated in the prelude's namespace)."""
    if isinstance(v, dict) and "__fn__" in v:
        return eval(v["__fn__"], ns)
    if isinstance(v, dict):
        return {k: materialize(x, ns) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [materialize(x, ns) for x in v]
    return v


def build(spec: dict, seed: int = 0) -> dict:
    ns: dict = {}
    exec(spec.get("prelude", ""), ns)
    exec(spec["reference"], ns)
    exec(spec["make_inputs"], ns)
    ref, make_inputs = ns[spec["entry_point"]], ns["make_inputs"]
    try:
        import numpy as np
        rng = np.random.default_rng(seed)
    except ImportError:
        rng = random.Random(seed)
    cases = []
    for _ in range(spec.get("n_cases", 8)):
        inp = make_inputs(rng)
        args, kwargs = inp.get("args", []), inp.get("kwargs", {})
        expected = ref(*materialize(args, ns), **materialize(kwargs, ns))
        cases.append({"args": encode(args), "kwargs": encode(kwargs), "expected": encode(expected)})
    return {
        "id": spec["id"] + (f"@seed{seed}" if seed else ""),
        "mode": "implement",
        "paper": spec["paper"],
        "repo": spec["repo"],
        "excerpt": spec["excerpt"].strip(),
        "signature": spec["signature"].strip(),
        "docstring": spec.get("docstring", "").strip(),
        "entry_point": spec["entry_point"],
        "tests": {
            "prelude": spec.get("prelude", ""),
            "cases": cases,
            "rtol": spec.get("rtol", 1e-5),
            "atol": spec.get("atol", 1e-6),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("-o", "--out")
    ap.add_argument("--fresh-seed", type=int, default=0)
    a = ap.parse_args()
    item = build(yaml.safe_load(Path(a.spec).read_text()), seed=a.fresh_seed)
    text = json.dumps(item)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
    else:
        sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
