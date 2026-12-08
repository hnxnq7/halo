"""Runs inside the sandbox. Usage: python -I _runner.py <workdir>. Prints one line: P2C_RESULT {json}."""
import json
import sys
import traceback

workdir = sys.argv[1]
sys.path.insert(0, workdir)


def decode(v):
    # {"__ndarray__": [...], "dtype": "float64"} -> numpy array; everything else as is
    if isinstance(v, dict) and "__tensor__" in v:
        import torch
        return torch.tensor(v["__tensor__"], dtype=getattr(torch, v["dtype"]))
    if isinstance(v, dict) and "__ndarray__" in v:
        import numpy as np
        return np.asarray(v["__ndarray__"], dtype=v.get("dtype", "float64"))
    if isinstance(v, dict):
        return {k: decode(x) for k, x in v.items()}
    if isinstance(v, list):
        return [decode(x) for x in v]
    return v


def close(a, b, rtol, atol):
    try:
        import numpy as np
    except ImportError:
        np = None
    if isinstance(b, dict):
        return isinstance(a, dict) and a.keys() == b.keys() and all(close(a[k], b[k], rtol, atol) for k in b)
    if isinstance(b, (list, tuple)) and not (np is not None and hasattr(b, "shape")):
        if hasattr(a, "tolist") and not isinstance(a, (list, tuple)):
            a = a.tolist()
        return isinstance(a, (list, tuple)) and len(a) == len(b) and all(close(x, y, rtol, atol) for x, y in zip(a, b))
    if np is not None:
        try:
            a_arr = np.asarray(a.detach().cpu().numpy() if hasattr(a, "detach") else a, dtype=float)
            b_arr = np.asarray(b, dtype=float)
            return a_arr.shape == b_arr.shape and bool(np.allclose(a_arr, b_arr, rtol=rtol, atol=atol, equal_nan=True))
        except (TypeError, ValueError):
            pass
    return a == b


def main():
    spec = json.load(open(f"{workdir}/spec.json"))
    res = {"passed": 0, "total": len(spec["cases"]), "details": []}
    try:
        import candidate
        fn = getattr(candidate, spec["entry_point"])
    except Exception:
        res["error"] = "import: " + traceback.format_exc(limit=2)[-600:]
        print("P2C_RESULT " + json.dumps(res))
        return
    for i, case in enumerate(spec["cases"]):
        try:
            got = fn(*decode(case.get("args", [])), **decode(case.get("kwargs", {})))
            ok = close(got, decode(case["expected"]), spec["rtol"], spec["atol"])
            res["details"].append({"case": i, "ok": bool(ok)})
            res["passed"] += int(bool(ok))
        except Exception as e:  # a failing case, not a crash of the whole run
            res["details"].append({"case": i, "ok": False, "exc": f"{type(e).__name__}: {e}"[:300]})
    print("P2C_RESULT " + json.dumps(res))


main()
