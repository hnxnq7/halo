"""Implement-mode eval: pass@1 on hidden tests, against any OpenAI-compatible server (vLLM).

eval/score_model.py runs it for one model and one seed; compare models by changing only --model and --seed.

  python projects/paper2code/eval/run_eval.py \
      --items data/eval/implement.jsonl --server $VLLM_SERVER_URL --model <served model name> --seed 0

Prints a JSON summary; --out also writes per-item results.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.sandbox import run_candidate  # noqa: E402
from prompts import extract_code, implement_messages  # noqa: E402


def chat(server: str, model: str, messages: list[dict], seed: int, temperature: float, max_tokens: int) -> str:
    body = json.dumps({"model": model, "messages": messages, "seed": seed, "temperature": temperature,
                       "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(server.rstrip("/") + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', 'EMPTY')}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--server", default=os.environ.get("VLLM_SERVER_URL", "http://localhost:8000"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()

    items = [json.loads(l) for l in Path(a.items).read_text().splitlines() if l.strip()]
    if a.limit:
        items = items[: a.limit]

    def one(item: dict) -> dict:
        if "unavailable" in item:
            return {"id": item["id"], "pass": False, "frac": 0.0, "error": f"unavailable: {item['unavailable']}", "response": None}
        try:
            text = chat(a.server, a.model, implement_messages(item), a.seed, a.temperature, a.max_tokens)
        except Exception as e:
            return {"id": item["id"], "pass": False, "frac": 0.0, "error": f"request: {e}"}
        r = run_candidate(extract_code(text), item)
        return {"id": item["id"], "pass": r.all_passed, "frac": r.frac, "error": r.error, "response": text}

    with cf.ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(one, items))

    n = len(results)
    summary = {
        "model": a.model, "seed": a.seed, "n_items": n,
        "pass_at_1": sum(r["pass"] for r in results) / max(n, 1),
        "mean_test_frac": sum(r["frac"] for r in results) / max(n, 1),
        "request_errors": sum(1 for r in results if (r.get("error") or "").startswith("request")),
    }
    if a.out:
        Path(a.out).write_text("\n".join(json.dumps(r) for r in results))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
