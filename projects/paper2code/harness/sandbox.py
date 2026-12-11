"""Run untrusted, model-written Python against golden test cases, in a subprocess sandbox.

The candidate code, the case inputs and a small runner go into a temp dir. The runner imports the candidate, calls
the target function on each case's inputs and writes the outputs to a file; this process compares them with the
expected outputs, which never enter the temp dir. The runner uses `python -I`, a timeout and, when available,
bubblewrap (bwrap) with no network and a read-only filesystem; without bwrap it falls back to a plain subprocess.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

RUNNER = Path(__file__).with_name("_runner.py")


@dataclass
class RunResult:
    passed: int = 0
    total: int = 0
    error: str | None = None  # syntax error, import error, timeout, crash
    details: list[dict] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return self.error is None and self.total > 0 and self.passed == self.total

    @property
    def frac(self) -> float:
        return 0.0 if self.total == 0 else self.passed / self.total


def _bwrap_prefix(workdir: str) -> list[str]:
    if os.environ.get("P2C_NO_BWRAP") or not shutil.which("bwrap"):
        return []
    return [
        "bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
        "--tmpfs", "/tmp", "--bind", workdir, workdir, "--unshare-net", "--die-with-parent",
    ]


def _to_np(x):
    # Tensors compare in float32 on both sides (the runner sends tensor outputs as float32), arrays in float64.
    import numpy as np
    if isinstance(x, dict) and "__tensor__" in x:
        return np.asarray(x["__tensor__"], dtype=float).astype(np.float32)
    if isinstance(x, dict):
        x = x.get("__array__", x.get("__ndarray__"))
    return np.asarray(x, dtype=float)


def _is_array(x) -> bool:
    return isinstance(x, dict) and bool({"__array__", "__tensor__", "__ndarray__"} & x.keys())


def close(got, want, rtol: float, atol: float) -> bool:
    """Whether the candidate's encoded output `got` matches the expected value `want` (both as JSON-decoded)."""
    import numpy as np
    if isinstance(want, dict) and not _is_array(want):
        return (isinstance(got, dict) and not _is_array(got) and got.keys() == want.keys()
                and all(close(got[k], want[k], rtol, atol) for k in want))
    if isinstance(want, list) and _is_array(got):
        got = got["__array__"]
    if isinstance(want, list):
        return isinstance(got, list) and len(got) == len(want) and all(close(a, b, rtol, atol) for a, b in zip(got, want))
    try:
        a, b = _to_np(got), _to_np(want)
        return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))
    except (TypeError, ValueError):
        return got == want


def run_candidate(code: str, item: dict, timeout: float = 30.0) -> RunResult:
    """Score `code` (the model's implementation) against `item["tests"]`."""
    tests = item["tests"]
    cases = tests["cases"]
    rtol, atol = tests.get("rtol", 1e-5), tests.get("atol", 1e-6)
    with tempfile.TemporaryDirectory(prefix="p2c_") as d:
        Path(d, "candidate.py").write_text(tests.get("prelude", "") + "\n\n" + code)
        Path(d, "inputs.json").write_text(json.dumps({
            "entry_point": item["entry_point"],
            "cases": [{k: v for k, v in c.items() if k != "expected"} for c in cases],
        }))
        shutil.copy(RUNNER, Path(d, "_runner.py"))
        cmd = _bwrap_prefix(d) + [sys.executable, "-I", str(Path(d, "_runner.py")), d]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=d)
        except subprocess.TimeoutExpired:
            return RunResult(total=len(cases), error="timeout")
        try:
            out = json.loads(Path(d, "outputs.json").read_text())
            outputs = out["outputs"]
            assert isinstance(outputs, list)
        except Exception:
            tail = (proc.stderr or proc.stdout)[-800:]
            return RunResult(total=len(cases), error=f"crash: {tail}")
    if out.get("error"):
        return RunResult(total=len(cases), error=str(out["error"])[:800])
    res = RunResult(total=len(cases))
    for i, case in enumerate(cases):
        o = outputs[i] if i < len(outputs) and isinstance(outputs[i], dict) else {"exc": "no output"}
        if "value" not in o:
            res.details.append({"case": i, "ok": False, "exc": str(o.get("exc"))[:300]})
            continue
        try:
            ok = close(o["value"], case["expected"], rtol, atol)
        except Exception:  # a malformed output fails its case
            ok = False
        res.details.append({"case": i, "ok": bool(ok)})
        res.passed += int(bool(ok))
    return res
