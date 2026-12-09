"""Runs inside the sandbox. Usage: python -I _runner.py <workdir>. Prints one line: P2C_RESULT {json}."""
import json
import os
import sys
import traceback

workdir = sys.argv[1]
sys.path.insert(0, workdir)
try:  # bound before the candidate is imported, so reassigning numpy's or json's attributes cannot change a verdict
    import numpy as _np
    _allclose, _asarray = _np.allclose, _np.asarray
except ImportError:
    _np = None
_dumps, _write, _exit = json.dumps, os.write, os._exit


def decode(v, ns=None):
    # arrays, tensors and {"__fn__": "lambda ..."} callables (evaluated in the candidate's namespace)
    if isinstance(v, dict) and "__fn__" in v:
        return eval(v["__fn__"], ns)
    if isinstance(v, dict) and "__tensor__" in v:
        import torch
        return torch.tensor(v["__tensor__"], dtype=getattr(torch, v["dtype"]))
    if isinstance(v, dict) and "__ndarray__" in v:
        import numpy as np
        return np.asarray(v["__ndarray__"], dtype=v.get("dtype", "float64"))
    if isinstance(v, dict):
        return {k: decode(x, ns) for k, x in v.items()}
    if isinstance(v, list):
        return [decode(x, ns) for x in v]
    return v


def close(a, b, rtol, atol):
    np = _np
    if isinstance(b, dict):
        return isinstance(a, dict) and a.keys() == b.keys() and all(close(a[k], b[k], rtol, atol) for k in b)
    if isinstance(b, (list, tuple)) and not (np is not None and hasattr(b, "shape")):
        if hasattr(a, "tolist") and not isinstance(a, (list, tuple)):
            a = a.tolist()
        return isinstance(a, (list, tuple)) and len(a) == len(b) and all(close(x, y, rtol, atol) for x, y in zip(a, b))
    if np is not None:
        def to_np(x):  # .float() first: numpy has no bfloat16
            return x.detach().float().cpu().numpy() if hasattr(x, "detach") else _asarray(x, dtype=float)
        try:
            a_arr, b_arr = to_np(a), to_np(b)
            return a_arr.shape == b_arr.shape and bool(_allclose(a_arr, b_arr, rtol=rtol, atol=atol, equal_nan=True))
        except (TypeError, ValueError):
            pass
    return a == b


def report(res):
    # os._exit skips atexit handlers, so nothing the candidate registered can print after the verdict
    _write(1, ("\nP2C_RESULT " + _dumps(res) + "\n").encode())
    _exit(0)


def main():
    with open(f"{workdir}/spec.json") as f:
        spec = json.load(f)
    os.remove(f"{workdir}/spec.json")  # the expected outputs never sit where the candidate can read them
    expected = [case.pop("expected") for case in spec["cases"]]
    res = {"passed": 0, "total": len(spec["cases"]), "details": []}
    try:
        import candidate
        fn = getattr(candidate, spec["entry_point"])
    except Exception:
        res["error"] = "import: " + traceback.format_exc(limit=2)[-600:]
        report(res)
    for i, case in enumerate(spec["cases"]):
        try:
            ns = vars(candidate)
            got = fn(*decode(case.get("args", []), ns), **decode(case.get("kwargs", {}), ns))
            ok = close(got, decode(expected[i]), spec["rtol"], spec["atol"])
            res["details"].append({"case": i, "ok": bool(ok)})
            res["passed"] += int(bool(ok))
        except Exception as e:  # a failing case, not a crash of the whole run
            res["details"].append({"case": i, "ok": False, "exc": f"{type(e).__name__}: {e}"[:300]})
    report(res)


main()
