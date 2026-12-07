"""CPU tests: build the toy item, then score a correct, a subtly wrong, and a crashing candidate."""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.sandbox import run_candidate  # noqa: E402
from pipeline.build_item import build  # noqa: E402
from prompts import extract_code, implement_messages  # noqa: E402

SPEC = yaml.safe_load((ROOT / "data/specs/example-softmax.yaml").read_text())
ITEM = build(SPEC)

CORRECT = """
def softmax(z):
    z = z - np.max(z, axis=-1, keepdims=True)
    return np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)
"""
# Plausible but unfaithful: skips the max-subtraction, so large logits overflow to nan.
UNSTABLE = """
def softmax(z):
    return np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)
"""
CRASH = "def softmax(z):\n    return undefined_name\n"


def test_correct_passes():
    assert run_candidate(CORRECT, ITEM).all_passed


def test_unfaithful_fails():
    r = run_candidate(UNSTABLE, ITEM)
    assert not r.all_passed and r.passed < r.total


def test_crash_fails_cleanly():
    r = run_candidate(CRASH, ITEM)
    assert r.passed == 0 and not r.all_passed


def test_syntax_error_reported():
    r = run_candidate("def softmax(z) return z", ITEM)
    assert r.error and r.error.startswith("import")


def test_fresh_seed_changes_cases():
    assert build(SPEC, seed=7)["tests"]["cases"] != ITEM["tests"]["cases"]


def test_prompt_roundtrip():
    msgs = implement_messages(ITEM)
    assert msgs[0]["content"].startswith("[mode: implement]")
    assert "softmax" in msgs[1]["content"]
    assert extract_code("text\n```python\nx = 1\n```\nmore").strip() == "x = 1"
