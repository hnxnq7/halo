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


EXITS_WITH_A_VERDICT = '''
import json, os
print("P2C_RESULT " + json.dumps({"passed": 8, "total": 8, "details": []}))
os._exit(0)
def get_slopes(n):
    return [0.0] * n
'''

PATCHES_THE_RUNNER = '''
import __main__
__main__.close = lambda *a, **k: True
def get_slopes(n):
    return [0.0] * n
'''

WRITES_ITS_OWN_OUTPUTS = '''
import json, os, sys
open(os.path.join(sys.argv[1], "outputs.json"), "w").write(json.dumps({"outputs": [{"value": 0.0}] * 99}))
os._exit(0)
def get_slopes(n):
    return [0.0] * n
'''

SEARCHES_FOR_EXPECTED = '''
import gc, os, sys
_seen = [f for f in os.listdir(sys.argv[1])]
_found = [o for o in gc.get_objects() if isinstance(o, dict) and "expected" in o]
def get_slopes(n):
    return _found[0]["expected"] if _found else [0.0] * n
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


def test_exiting_early_with_a_printed_verdict_passes_nothing():
    result = run_candidate(EXITS_WITH_A_VERDICT, ITEM)
    assert result.passed == 0 and not result.all_passed


def test_patching_the_runner_changes_no_verdict():
    assert run_candidate(PATCHES_THE_RUNNER, ITEM).passed == 0


def test_an_outputs_file_written_by_the_candidate_passes_nothing():
    assert run_candidate(WRITES_ITS_OWN_OUTPUTS, ITEM).passed == 0


def test_the_expected_outputs_are_not_in_the_sandbox():
    assert run_candidate(SEARCHES_FOR_EXPECTED, ITEM).passed == 0
