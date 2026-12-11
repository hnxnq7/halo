"""Runs inside the sandbox. Usage: python -I _runner.py <workdir>.

Calls the candidate on each case's inputs and writes the encoded outputs to <workdir>/outputs.json. It never sees the
expected outputs: the parent process compares them, so nothing the candidate does here can change a verdict.
"""
import json
import os
import sys
import traceback

workdir = sys.argv[1]
sys.path.insert(0, workdir)
_dumps, _open, _exit = json.dumps, open, os._exit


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


def encode(v):
    if hasattr(v, "detach"):  # torch tensor; .float() first since numpy has no bfloat16
        t = v.detach().cpu()
        return {"__array__": (t.float() if t.is_floating_point() else t).tolist()}
    if type(v).__module__ == "numpy":
        return {"__array__": v.tolist()} if hasattr(v, "shape") and v.shape != () else v.item()
    if isinstance(v, dict):
        return {str(k): encode(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [encode(x) for x in v]
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return {"__unencodable__": type(v).__name__}


def finish(res):
    with _open(f"{workdir}/outputs.json", "w") as f:
        f.write(_dumps(res))
    _exit(0)  # skips atexit handlers the candidate may have registered


def main():
    with open(f"{workdir}/inputs.json") as f:
        spec = json.load(f)
    res = {"outputs": []}
    try:
        import candidate
        fn = getattr(candidate, spec["entry_point"])
    except Exception:
        res["error"] = "import: " + traceback.format_exc(limit=2)[-600:]
        finish(res)
    for case in spec["cases"]:
        try:
            ns = vars(candidate)
            got = fn(*decode(case.get("args", []), ns), **decode(case.get("kwargs", {}), ns))
            res["outputs"].append({"value": encode(got)})
        except Exception as e:  # a failing case, not a crash of the whole run
            res["outputs"].append({"exc": f"{type(e).__name__}: {e}"[:300]})
    finish(res)


main()
