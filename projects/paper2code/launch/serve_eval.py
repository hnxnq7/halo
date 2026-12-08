"""Serve a model on Halo's Inkling 2 vLLM image on Modal and score it on paper2code's implement items.

Run from the repository root (no local GPU needed):
    modal run projects/paper2code/launch/serve_eval.py                        # base Inkling-2-Mini, seed 0
    modal run projects/paper2code/launch/serve_eval.py --seed 1 --limit 5     # quick check
    modal run projects/paper2code/launch/serve_eval.py --split train         # the training specs instead

It builds every spec in data/eval_specs/ (held-out papers; --split train for data/specs/) into a test item, starts `vllm serve`, waits for /health, asks the model
to implement each item and runs the hidden tests. It prints the eval summary and writes per-item results to
the Modal volume "halo-runs" under /evals/.
"""
from pathlib import Path

import modal

PROJECT = Path(__file__).resolve().parents[1]
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133"  # Halo's published Inkling 2 server tag

app = modal.App("paper2code-serve-eval")

image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    # Halo's sitecustomize shadows Modal's, so Modal's client must live in the image (human-docs/modal.md).
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' pyyaml einops")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/halo/hf"})
    .add_local_dir(PROJECT, "/root/paper2code", ignore=["**/__pycache__", "**/.pytest_cache"])
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def serve_and_eval(model: str, served_name: str, seed: int, limit: int, max_tokens: int, split: str,
                   adapter: str = "") -> str:
    import glob
    import json
    import subprocess
    import sys

    import yaml

    sys.path.insert(0, "/root/paper2code")
    from pipeline.build_item import build

    items_path = Path("/tmp/items.jsonl")
    folder = "eval_specs" if split == "eval" else "specs"
    specs = sorted(p for p in glob.glob(f"/root/paper2code/data/{folder}/*.yaml") if "example-" not in p)
    items_path.write_text("\n".join(json.dumps(build(yaml.safe_load(Path(p).read_text()), seed=seed)) for p in specs))
    print(f"built {len(specs)} {split} items (seed {seed})")

    sys.path.insert(0, "/root/paper2code/launch")
    from vllm_server import start_vllm

    server = start_vllm(model, served_name, adapter=adapter)
    print("server healthy")

    out = f"/mnt/halo/evals/{served_name}-{split}-seed{seed}.jsonl"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "/root/paper2code/eval/run_eval.py", "--items", str(items_path),
           "--server", "http://localhost:8000", "--model", served_name, "--seed", str(seed),
           "--max-tokens", str(max_tokens), "--out", out]
    if limit:
        cmd += ["--limit", str(limit)]
    summary = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    server.terminate()
    volume.commit()
    return summary


@app.local_entrypoint()
def main(model: str = "thinkingmachines/Inkling-2-Mini", served_name: str = "inkling-2-mini-base",
         seed: int = 0, limit: int = 0, max_tokens: int = 8192, split: str = "eval", adapter: str = "") -> None:
    print(serve_and_eval.spawn(model, served_name, seed, limit, max_tokens, split, adapter))
