"""The one eval command: serve a model with vLLM and score it on the held-out implement items.

Runs inside Halo's Inkling 2 vLLM image on one 96 GB+ GPU (we measured on an H200), from the repository root:

    docker run --rm --gpus all -v "$PWD:/repo" -w /repo public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133 \
        python3 projects/paper2code/eval/score_model.py --model thinkingmachines/Inkling-2-Mini --seed 0

--model is a Hub id or a local directory in the release layout. It builds every spec in data/eval_specs/ into a test
item at --seed (fresh inputs per seed), starts `vllm serve`, asks the model to implement each item, runs the hidden
tests and prints a JSON summary (pass@1 = items whose every test passes; mean_frac = mean fraction of tests passed).
About 10 minutes per seed on an H200 once the weights are cached.
"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "launch"))
from pipeline.build_item import build  # noqa: E402
from vllm_server import URL, start_vllm  # noqa: E402


def build_items(split: str, seed: int, path: Path) -> int:
    folder = {"eval": "eval_specs", "test": "test_specs", "train": "specs"}[split]
    specs = sorted(p for p in glob.glob(str(PROJECT / "data" / folder / "*.yaml")) if "example-" not in p)
    path.write_text("\n".join(json.dumps(_item(yaml.safe_load(Path(p).read_text()), seed)) for p in specs))
    return len(specs)


def _item(spec: dict, seed: int) -> dict:
    """The spec's item, or a stub that scores as failed when this image lacks a module its reference needs."""
    try:
        return build(spec, seed=seed)
    except ModuleNotFoundError as e:
        print(f"{spec['id']}: cannot build here ({e}); it counts as failed for every model", flush=True)
        return {"id": spec["id"], "unavailable": str(e)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", choices=["eval", "test", "train"], default="eval")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--served-name", default="model")
    ap.add_argument("--adapter", default="", help="an adapter directory vLLM loads beside --model (other families)")
    ap.add_argument("--out", default="", help="also write per-item results here (JSONL)")
    args = ap.parse_args()

    items = Path(tempfile.mkdtemp()) / "items.jsonl"
    n = build_items(args.split, args.seed, items)
    print(f"built {n} {args.split} items (seed {args.seed})", flush=True)

    server = start_vllm(args.model, args.served_name, adapter=args.adapter)
    try:
        cmd = [sys.executable, str(PROJECT / "eval" / "run_eval.py"), "--items", str(items), "--server", URL,
               "--model", args.served_name, "--seed", str(args.seed), "--max-tokens", str(args.max_tokens)]
        if args.out:
            cmd += ["--out", args.out]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        summary = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    finally:
        server.terminate()
        server.wait(timeout=120)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
