"""Halo smoke test: 4 steps of LoRA SFT on Inkling-2-Mini, one H200 on Modal.

Run from your laptop (no local GPU needed):
    modal run projects/paper2code/launch/smoke_test.py

It uses Halo's shipped example examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml
(ultrachat data) and only proves the stack works: image pulls, model loads, LoRA trains,
adapter saves to the Modal volume "halo-runs".
"""
from pathlib import Path

import modal

app = modal.App("halo-inkling-mini-smoke")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200",  # 141 GB. Mini at EP1 needs a 96 GB+ card; an 80 GB H100 won't fit.
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def smoke() -> int:
    import os
    import subprocess

    import whitehalo as wh

    for sub in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    subprocess.run(["nvidia-smi"], check=False)

    os.chdir("/workspace")
    result = wh.sft(
        wh.example("examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml"),
        overrides=[
            wh.override("max_steps", 4),
            wh.override("save_strategy", "steps"),
            wh.override("save_steps", 4),
            wh.override("eval_strategy", "no"),
            wh.override("report_to", "none"),
            wh.override("output_dir", "/mnt/halo/checkpoints/inkling2-mini-smoke"),
        ],
    )
    volume.commit()
    print("return code:", result.returncode)
    return result.returncode


@app.local_entrypoint()
def main() -> None:
    rc = smoke.remote()
    print("SMOKE TEST", "PASSED" if rc == 0 else f"FAILED (rc={rc})")
