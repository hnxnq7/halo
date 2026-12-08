"""LoRA SFT of Inkling-2-Mini on paper2code data on Modal, then fold the adapter into a servable copy of the release.

Run from the repository root:
    modal run projects/paper2code/launch/train_sft.py --run-name sft-v1
    modal run projects/paper2code/launch/train_sft.py --run-name sft-v1 --epochs 4 --general-rows 3000

Steps, all on the "halo-runs" volume:
  1. build /data/<run>/sft.jsonl: implement rows from the specs, explain rows from /data/explain.jsonl if that file
     exists on the volume, and general chat rows from UltraChat so general skills do not regress;
  2. train with configs/sft-inkling2-mini-lora.yaml, dataset and schedule swapped for this run;
  3. fold the LoRA into a copy of the release at /served/<run> (pipeline/patch_release.py), which serve_eval.py
     serves with --model; `--fold` redoes only this step.
"""
from pathlib import Path

import modal

PROJECT = Path(__file__).resolve().parents[1]
REMOTE_PROJECT = "/workspace/projects/paper2code"

app = modal.App("paper2code-train-sft")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' einops")
    .env({
        "PYTHONPATH": "/workspace", "HALO_IN_CONTAINER": "1", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp", "HALO_DATA_ROOT": "/mnt/halo",
    })
    .add_local_dir(PROJECT, REMOTE_PROJECT, ignore=["**/__pycache__", "**/.pytest_cache"])
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("huggingface-secret")],
              timeout=3600, cpu=8)
def build_data(run_name: str, general_rows: int, general_frac: float) -> str:
    import json
    import subprocess
    import sys

    from datasets import load_dataset

    for sub in ("hf", "hf/datasets", "tmp", f"data/{run_name}"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)
    out_dir = Path(f"/mnt/halo/data/{run_name}")
    general = out_dir / "general.jsonl"
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=f"train_sft[:{general_rows}]")
    general.write_text("\n".join(json.dumps({"messages": [{"role": m["role"], "content": m["content"]}
                                                          for m in r["messages"]]}) for r in ds) + "\n")
    cmd = [sys.executable, f"{REMOTE_PROJECT}/pipeline/build_sft.py", "-o", str(out_dir / "sft.jsonl"),
           "--general", str(general), "--general-frac", str(general_frac)]
    explain = Path("/mnt/halo/data/explain.jsonl")
    if explain.exists():
        cmd += ["--explain", str(explain)]
    stats = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    volume.commit()
    return stats


def _fold_latest_adapter(run_name: str) -> str:
    """Fold the run's last adapter into a copy of the release at /mnt/halo/served/<run> (pipeline/patch_release.py),
    the form vLLM's Inkling 2 build serves."""
    import subprocess

    out = Path(f"/mnt/halo/checkpoints/{run_name}")
    adapters = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    adapter = adapters[-1] if adapters else out
    served = Path(f"/mnt/halo/served/{run_name}")
    subprocess.run(["python", f"{REMOTE_PROJECT}/pipeline/patch_release.py", "--adapter_dir", str(adapter),
                    "--output_dir", str(served)], check=True, cwd="/workspace")
    volume.commit()
    return f"adapter: {adapter}\nserved: {served}"


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("huggingface-secret")],
              timeout=2 * 3600, cpu=8, memory=131072)
def fold_only(run_name: str) -> str:
    return _fold_latest_adapter(run_name)


@app.function(image=image, gpu="H200", volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=6 * 3600)
def train_and_merge(run_name: str, epochs: float, learning_rate: float, grad_accum: int, lora_r: int) -> str:
    import os
    import subprocess

    import whitehalo as wh
    import yaml

    os.chdir("/workspace")
    base_cfg = yaml.safe_load(Path(f"{REMOTE_PROJECT}/configs/sft-inkling2-mini-lora.yaml").read_text())
    out = Path(f"/mnt/halo/checkpoints/{run_name}")
    run_overrides = {
        "num_train_epochs": epochs, "learning_rate": learning_rate, "gradient_accumulation_steps": grad_accum,
        "lora_r": lora_r, "lora_alpha": 2 * lora_r, "warmup_steps": 4, "eval_strategy": "no", "test_size": 0.02,
        "save_strategy": "epoch", "save_only_model": True, "save_total_limit": 1, "report_to": "none",
    }
    keep = {k: v for k, v in base_cfg.items() if k not in ("model_name_or_path", "output_dir", "dataset", "eval_steps")}
    keep.update(run_overrides)
    cfg = wh.InlineConfig(
        model_name_or_path=base_cfg["model_name_or_path"],
        output_dir=out,
        dataset=(f"/mnt/halo/data/{run_name}/sft.jsonl",),
        extra=tuple(wh.ConfigEntry(key=k, value=v) for k, v in keep.items()),
    )
    result = wh.sft(cfg)
    volume.commit()
    if result.returncode != 0:
        return f"training failed with return code {result.returncode}"

    return fold_only.remote(run_name)


@app.function(image=modal.Image.debian_slim(python_version="3.12"), timeout=24 * 3600)
def run_all(run_name: str, epochs: float, learning_rate: float, grad_accum: int, lora_r: int, general_rows: int,
            general_frac: float, skip_data: bool) -> str:
    """Run the whole job in the cloud, so `modal run --detach` survives the local client exiting."""
    out = [] if skip_data else [build_data.remote(run_name, general_rows, general_frac)]
    out.append(train_and_merge.remote(run_name, epochs, learning_rate, grad_accum, lora_r))
    return "\n".join(out)


@app.local_entrypoint()
def main(run_name: str = "sft-v1", epochs: float = 3.0, learning_rate: float = 1e-4, grad_accum: int = 4,
         lora_r: int = 32, general_rows: int = 3000, general_frac: float = 0.3, skip_data: bool = False,
         fold: bool = False) -> None:
    if fold:  # only fold the run's latest adapter into a servable release copy, without training
        print(fold_only.spawn(run_name))
        return
    print(run_all.spawn(run_name, epochs, learning_rate, grad_accum, lora_r, general_rows, general_frac, skip_data))
    print(f"\nnext: modal run projects/paper2code/launch/serve_eval.py "
          f"--model /mnt/halo/served/{run_name} --served-name {run_name}")
