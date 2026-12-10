"""Serve a model on Halo's Inkling 2 vLLM image on Modal and score it on paper2code's implement items.

Run from the repository root (no local GPU needed):
    modal run projects/paper2code/launch/serve_eval.py                        # base Inkling-2-Mini, seed 0
    modal run projects/paper2code/launch/serve_eval.py --seed 1 --limit 5     # quick check
    modal run projects/paper2code/launch/serve_eval.py --split train         # the training specs instead

It runs eval/score_model.py (the eval command, which serves the model and scores data/eval_specs/, or data/specs/
with --split train) in Halo's vLLM image and writes per-item results to the Modal volume "halo-runs" under /evals/.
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
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' pyyaml einops datasets scipy")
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
    """Runs eval/score_model.py, the project's eval command, and keeps per-item results on the volume."""
    import subprocess
    import sys

    out = f"/mnt/halo/evals/{served_name}-{split}-seed{seed}.jsonl"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "/root/paper2code/eval/score_model.py", "--model", model, "--served-name", served_name,
           "--seed", str(seed), "--split", split, "--max-tokens", str(max_tokens), "--out", out]
    if limit:
        cmd += ["--limit", str(limit)]
    if adapter:
        cmd += ["--adapter", adapter]
    result = subprocess.run(cmd, capture_output=True, text=True)
    volume.commit()
    if result.returncode != 0:
        raise RuntimeError(f"score_model.py failed ({result.returncode}):\n{result.stderr[-4000:]}")
    return result.stdout


@app.function(
    image=image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def serve_regression(model: str, served_name: str, seed: int) -> str:
    """Serves the model and runs eval/regression.py (HumanEval and a GSM8K slice); keeps the result on the volume."""
    import subprocess
    import sys

    sys.path.insert(0, "/root/paper2code/launch")
    from vllm_server import URL, start_vllm

    out = f"/mnt/halo/evals/regression-{served_name}-seed{seed}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    server = start_vllm(model, served_name)
    try:
        result = subprocess.run([sys.executable, "/root/paper2code/eval/regression.py", "--server", URL,
                                 "--model", served_name, "--seed", str(seed), "--out", out],
                                capture_output=True, text=True)
    finally:
        server.terminate()
    volume.commit()
    if result.returncode != 0:
        raise RuntimeError(f"regression.py failed ({result.returncode}):\n{result.stderr[-4000:]}")
    return result.stdout


@app.local_entrypoint()
def main(model: str = "thinkingmachines/Inkling-2-Mini", served_name: str = "inkling-2-mini-base",
         seed: int = 0, limit: int = 0, max_tokens: int = 8192, split: str = "eval", adapter: str = "") -> None:
    print(serve_and_eval.spawn(model, served_name, seed, limit, max_tokens, split, adapter))
