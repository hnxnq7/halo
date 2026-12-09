"""General-ability regression check: HumanEval (pass@1 on its own tests) and a GSM8K slice (final-number match),
against an OpenAI-compatible server, so a paper2code model can be compared with its base on tasks it was not trained on.

    python3 projects/paper2code/eval/regression.py --server http://localhost:8000 --model model --out results.json

HumanEval solutions run in the same sandbox as the paper2code tests (harness/sandbox.py's subprocess, 30 s each).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prompts import extract_code  # noqa: E402


def chat(server: str, model: str, content: str, seed: int, max_tokens: int) -> str | None:
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": content}], "seed": seed,
                       "temperature": 0.6, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(server.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)["choices"][0]["message"].get("content")


def humaneval_passes(problem: dict, answer: str | None) -> bool:
    if not answer:
        return False
    code = extract_code(answer) or answer
    program = f"{code}\n\n{problem['test']}\n\ncheck({problem['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        Path(d, "prog.py").write_text(program)
        try:
            return subprocess.run([sys.executable, "-I", "prog.py"], cwd=d, capture_output=True,
                                  timeout=30).returncode == 0
        except subprocess.TimeoutExpired:
            return False


def last_number(text: str | None) -> str | None:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text or "")
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--model", default="model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gsm8k", type=int, default=200, help="first N GSM8K test problems")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    he = list(load_dataset("openai/openai_humaneval", split="test"))
    gsm = list(load_dataset("openai/gsm8k", "main", split="test"))[: args.gsm8k]
    he_prompts = [f"Complete this Python function. Reply with the whole function in one ```python block.\n\n"
                  f"```python\n{p['prompt']}```" for p in he]
    gsm_prompts = [f"{p['question']}\n\nSolve it step by step, then give the final answer as a number on the last "
                   f"line, after 'Answer:'." for p in gsm]

    with cf.ThreadPoolExecutor(32) as ex:
        he_answers = list(ex.map(lambda q: chat(args.server, args.model, q, args.seed, args.max_tokens), he_prompts))
        gsm_answers = list(ex.map(lambda q: chat(args.server, args.model, q, args.seed, args.max_tokens), gsm_prompts))
    with cf.ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        he_ok = list(ex.map(humaneval_passes, he, he_answers))
    gsm_ok = [last_number(a) == p["answer"].split("####")[-1].strip().replace(",", "") for p, a in zip(gsm, gsm_answers)]

    summary = {"model": args.model, "seed": args.seed,
               "humaneval_pass_at_1": sum(he_ok) / len(he_ok), "humaneval_n": len(he_ok),
               "humaneval_no_answer": sum(a is None for a in he_answers),
               "gsm8k_accuracy": sum(gsm_ok) / len(gsm_ok), "gsm8k_n": len(gsm_ok),
               "gsm8k_no_answer": sum(a is None for a in gsm_answers)}
    print(json.dumps(summary, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "humaneval": he_ok, "gsm8k": gsm_ok}))


if __name__ == "__main__":
    main()
