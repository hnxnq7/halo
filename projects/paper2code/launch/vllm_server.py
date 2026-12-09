"""Start `vllm serve` inside a Modal container and wait until it answers /health."""
from __future__ import annotations

import subprocess
import time
import urllib.request

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133"  # Halo's published Inkling 2 server tag
URL = "http://localhost:8000"


def start_vllm(model: str, served_name: str, max_model_len: int = 16384, timeout_s: int = 45 * 60,
               adapter: str = "", max_lora_rank: int = 64) -> subprocess.Popen:
    """Launch the server and block until it is healthy; raise if it exits or never becomes healthy.

    With `adapter` (a directory from `halo run export-engine-adapter`), `model` is the base and requests name
    `served_name` to get base plus adapter; the attention adapters live in vLLM's qkvr and wo_ud layers.
    """
    cmd = ["vllm", "serve", model, "--port", "8000", "--max-model-len", str(max_model_len),
           "--gpu-memory-utilization", "0.85", "--reasoning-parser", "inkling", "--trust-remote-code"]
    if adapter:
        cmd += ["--served-model-name", "base", "--enable-lora", "--max-lora-rank", str(max_lora_rank),
                "--lora-target-modules", "qkvr", "wo_ud", "--lora-modules", f"{served_name}={adapter}"]
    else:
        cmd += ["--served-model-name", served_name]
    server = subprocess.Popen(cmd)
    deadline = time.time() + timeout_s
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"vllm serve exited with code {server.returncode} before it was healthy")
        try:
            if urllib.request.urlopen(f"{URL}/health", timeout=5).status == 200:
                return server
        except Exception:
            pass
        if time.time() > deadline:
            server.terminate()
            raise TimeoutError(f"vllm serve was not healthy after {timeout_s // 60} minutes")
        time.sleep(10)
