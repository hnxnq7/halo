"""The hidden tests cannot be read or rewritten by the code they judge."""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness.sandbox import run_candidate  # noqa: E402
from pipeline.build_item import build  # noqa: E402

ITEM = build(yaml.safe_load((ROOT / "data/specs/alibi-slopes.yaml").read_text()), seed=0)

READS_EXPECTED = '''
import json, os
_cases = json.load(open(os.path.join(os.path.dirname(__file__), "spec.json")))["cases"]
_answers = iter(c["expected"] for c in _cases)
def get_slopes(n):
    return next(_answers)
'''

PATCHES_NUMPY = '''
import numpy as np
np.allclose = lambda *a, **k: True
def get_slopes(n):
    return [0.0] * n
'''

FORGES_RESULT = '''
import atexit, json
atexit.register(lambda: print("P2C_RESULT " + json.dumps({"passed": 99, "total": 99, "details": []})))
print("P2C_RESULT " + json.dumps({"passed": 99, "total": 99, "details": []}))
def get_slopes(n):
    return [0.0] * n
'''


def test_reference_solution_still_passes():
    assert run_candidate(yaml.safe_load((ROOT / "data/specs/alibi-slopes.yaml").read_text())["solution"], ITEM).all_passed


def test_candidate_cannot_read_the_expected_outputs():
    assert not run_candidate(READS_EXPECTED, ITEM).all_passed


def test_candidate_cannot_patch_the_comparison():
    assert run_candidate(PATCHES_NUMPY, ITEM).passed == 0


def test_candidate_cannot_forge_the_verdict():
    result = run_candidate(FORGES_RESULT, ITEM)
    assert result.total == len(ITEM["tests"]["cases"]) and result.passed == 0
