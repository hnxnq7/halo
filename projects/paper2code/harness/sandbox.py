"""Run untrusted, model-written Python against golden test cases, in a subprocess sandbox.

The candidate code and a small runner go into a temp dir. The runner imports the candidate, calls the
target function on each case's inputs, and compares with the expected outputs. It runs with `python -I`,
a timeout and, when available, inside bubblewrap (bwrap) with no network and a read-only filesystem.
bwrap isolates the candidate where it is installed; on a laptop without it we fall back to a plain subprocess.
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


def run_candidate(code: str, item: dict, timeout: float = 30.0) -> RunResult:
    """Score `code` (the model's implementation) against `item["tests"]`."""
    tests = item["tests"]
    with tempfile.TemporaryDirectory(prefix="p2c_") as d:
        Path(d, "candidate.py").write_text(tests.get("prelude", "") + "\n\n" + code)
        Path(d, "spec.json").write_text(json.dumps({
            "entry_point": item["entry_point"],
            "cases": tests["cases"],
            "rtol": tests.get("rtol", 1e-5),
            "atol": tests.get("atol", 1e-6),
        }))
        shutil.copy(RUNNER, Path(d, "_runner.py"))
        cmd = _bwrap_prefix(d) + [sys.executable, "-I", str(Path(d, "_runner.py")), d]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=d)
        except subprocess.TimeoutExpired:
            return RunResult(total=len(tests["cases"]), error="timeout")
    lines = [l for l in proc.stdout.splitlines() if l.startswith("P2C_RESULT ")]
    if not lines:
        tail = (proc.stderr or proc.stdout)[-800:]
        return RunResult(total=len(tests["cases"]), error=f"crash: {tail}")
    out = json.loads(lines[-1][len("P2C_RESULT "):])
    return RunResult(passed=out["passed"], total=out["total"], error=out.get("error"), details=out["details"])
