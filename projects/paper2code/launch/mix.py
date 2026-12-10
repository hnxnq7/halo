"""sft-mix1: sft-rft2's 378 Implement rows plus Eric's 132 Explain rows (x2), train like sft-rft2, eval seeds 0-11."""
import modal

app = modal.App("paper2code-mix")
volume = modal.Volume.from_name("halo-runs")
img = modal.Image.debian_slim(python_version="3.12").pip_install("modal")


@app.function(image=img, volumes={"/mnt/halo": volume}, timeout=24 * 3600, cpu=1)
def chain(run: str, explain_copies: int) -> str:
    import json
    from pathlib import Path
    volume.reload()
    rows = []
    for src in ["base-samples", "rft-samples"]:
        rows += [json.loads(l) for l in Path(f"/mnt/halo/data/{src}/rft.jsonl").read_text().splitlines() if l.strip()]
    n_impl = len(rows)
    ex = [json.loads(l) for l in Path("/mnt/halo/data/explain-harder/explain-harder-sft.jsonl").read_text().splitlines() if l.strip()]
    rows += ex * explain_copies
    out = Path(f"/mnt/halo/data/{run}/sft.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    volume.commit()
    print("data", n_impl, len(ex), explain_copies, len(rows))
    print(modal.Function.from_name("paper2code-train-sft", "train_and_merge").remote(run, 2.0, 5e-5, 4, 32))
    ev = modal.Function.from_name("paper2code-serve-eval", "serve_and_eval")
    calls = [ev.spawn(f"/mnt/halo/served/{run}", run, s, 0, 8192, "eval") for s in range(12)]
    res = []
    for c in calls:
        try:
            res.append(c.get()[-200:])
        except Exception as e:
            res.append(f"ERR {e!r}"[:300])
    return json.dumps({"implement": n_impl, "explain": len(ex), "copies": explain_copies, "evals": res})


@app.function(image=img, volumes={"/mnt/halo": volume}, timeout=24 * 3600, cpu=2, memory=16384)
def chain2(sample_call: str, run: str, explain_copies: int, per_prompt: int) -> str:
    """Wait for a sampling run, add its shortest fully passing completions (up to per_prompt per prompt) to
    sft-rft2's Implement rows and the Explain rows, train like sft-rft2, eval dev seeds 0-11."""
    import json
    from pathlib import Path
    print(modal.FunctionCall.from_id(sample_call).get())
    volume.reload()
    rows = []
    for src in ["base-samples", "rft-samples"]:
        rows += [json.loads(l) for l in Path(f"/mnt/halo/data/{src}/rft.jsonl").read_text().splitlines() if l.strip()]
    n_old = len(rows)
    new = 0
    for line in Path("/mnt/halo/data/mix1-samples/grpo_all.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        g = json.loads(line)
        passing = sorted(({"m": c[0], "n": len(c[0]["reasoning_content"]) + len(c[0]["content"])}
                          for c, r in zip(g["completions"], g["rewards"]) if r == 1.0), key=lambda x: x["n"])
        seen = set()
        for p in passing:
            if p["m"]["content"] in seen or p["n"] >= 20000:
                continue
            seen.add(p["m"]["content"])
            rows.append({"messages": g["prompt"] + [p["m"]], "source": f"rft:{g['spec']}"})
            new += 1
            if len(seen) == per_prompt:
                break
    ex = [json.loads(l) for l in Path("/mnt/halo/data/explain-harder/explain-harder-sft.jsonl").read_text().splitlines() if l.strip()]
    rows += ex * explain_copies
    out = Path(f"/mnt/halo/data/{run}/sft.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    volume.commit()
    print("data", n_old, new, len(ex), explain_copies, len(rows))
    print(modal.Function.from_name("paper2code-train-sft", "train_and_merge").remote(run, 2.0, 5e-5, 4, 32))
    ev = modal.Function.from_name("paper2code-serve-eval", "serve_and_eval")
    calls = [ev.spawn(f"/mnt/halo/served/{run}", run, s, 0, 8192, "eval") for s in range(12)]
    res = []
    for c in calls:
        try:
            res.append(c.get()[-200:])
        except Exception as e:
            res.append(f"ERR {e!r}"[:300])
    return json.dumps({"implement_old": n_old, "implement_new": new, "explain": len(ex), "evals": res})
