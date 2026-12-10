"""Collect the frozen Explain eval (branch explain-mode at 5feca9d7) for one served model; scoring runs separately.

Run from a directory holding wt5f/ (a checkout of explain-mode at 5feca9d7) and vllm_server.py (launch/ here):
    modal deploy explain_eval.py
    python -c "import modal; modal.Function.from_name('paper2code-explain-eval', 'collect').spawn('/mnt/halo/served/sft-mix1', 'sft-mix1', 'sft-mix1', 0)"
"""
import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133"
app = modal.App("paper2code-explain-eval")
volume = modal.Volume.from_name("halo-runs")
image = (modal.Image.from_registry(VLLM_IMAGE).entrypoint([])
         .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' pyyaml")
         .add_local_dir("wt5f", "/root/halo5f", copy=True)
         .add_local_file("vllm_server.py", "/root/vllm_server.py"))


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=3 * 3600)
def collect(model: str, served_name: str, run_name: str, seed: int = 0) -> str:
    import subprocess
    import sys
    from pathlib import Path
    sys.path.insert(0, "/root")
    from vllm_server import start_vllm
    root = Path("/mnt/halo/evals/explain")
    root.mkdir(parents=True, exist_ok=True)
    frozen = root / "frozen.json"
    py = [sys.executable, "-m", "projects.paper2code.explain.frozen_eval"]
    if not frozen.exists():
        subprocess.run([*py, "--freeze-only", "--frozen", str(frozen)], cwd="/root/halo5f", check=True)
    server = start_vllm(model, served_name)
    try:
        r = subprocess.run([*py, "--collect-only", "--frozen", str(frozen), "--output-dir", str(root / f"{run_name}-seed{seed}"),
                            "--server", "http://127.0.0.1:8000", "--model", served_name, "--seed", str(seed),
                            "--temperature", "0.6", "--max-tokens", "4096", "--workers", "4"],
                           cwd="/root/halo5f", capture_output=True, text=True)
    finally:
        server.terminate()
        volume.commit()
    return f"rc={r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}"
