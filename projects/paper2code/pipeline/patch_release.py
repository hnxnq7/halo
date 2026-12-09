"""Fold a saved attention LoRA adapter into a copy of its base release, keeping the release's own layout and config.

vLLM's Inkling 2 build serves Inkling-2-Mini only from the release layout: it refuses the config transformers writes on a
merged save, and Halo exports no engine adapter for the looped model. This writes the release's files unchanged except
for each adapted weight W, replaced by W + scaling * B @ A (computed in fp32, stored in the weight's dtype), under the
release's tensor name. Runs inside the Halo image.

    python patch_release.py --adapter_dir <run>/checkpoint-N --output_dir <dir>
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

from halo.checkpoint.adapters import find_adapter_weight_file, read_adapter_config, read_adapter_file
from halo.checkpoint.tools.adapter_merge import adapter_base_trust, load_base_for_adapter
from halo.checkpoint.tools.offline_export import resolve_adapter_base_revision
from halo.model_loading.lazy_safetensors.meta_shell import instantiate_on_meta
from halo.model_loading.model_preparation import resolve_auto_model_class, resolve_build_config
from halo.trainers.grpo.rollout.adapter_sync import _build_hub_respeller


def resolve_deltas(adapter_dir: str) -> tuple[str, str | None, dict[str, torch.Tensor]]:
    """The base, its revision, and the fp32 weight delta of every adapted module under the release's tensor name."""
    config = read_adapter_config(adapter_dir)
    base_path = config["base_model_name_or_path"]
    trust = adapter_base_trust(adapter_dir, None)
    revision = resolve_adapter_base_revision(base_path, config.get("revision"), None)

    def build_base(path, *, excuse_task_head, text_only=False):
        build_config = resolve_build_config(path, revision=revision, trust_remote_code=trust)
        return instantiate_on_meta(path, resolve_auto_model_class(build_config, text_only=False), build_config,
                                   trust_remote_code=trust, config_only=True, revision=revision)

    base = load_base_for_adapter(adapter_dir, base_path, build_base, excuse_task_head=True, log=print).model
    respell = _build_hub_respeller(base)
    scaling = config["lora_alpha"] / (config["r"] ** 0.5 if config.get("use_rslora") else config["r"])
    state = read_adapter_file(find_adapter_weight_file(adapter_dir))
    deltas = {}
    for key, a in state.items():
        if ".lora_A." not in key:
            continue
        module = key.split(".lora_A.")[0]
        b = state[key.replace(".lora_A.", ".lora_B.")]
        hub = respell(module)
        if hub is None:
            raise ValueError(f"{module} has no release spelling to fold its adapter into")
        deltas[f"{hub}.weight"] = scaling * (b.float() @ a.float())
    return base_path, revision, deltas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    args = ap.parse_args()

    base_path, revision, deltas = resolve_deltas(args.adapter_dir)
    src = Path(snapshot_download(base_path, revision=revision)) if not os.path.isdir(base_path) else Path(base_path)
    out = Path(args.output_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    index_path = src / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text())["weight_map"] if index_path.exists() else None
    shards = sorted(set(weight_map.values())) if weight_map else ["model.safetensors"]
    stored = set(weight_map) if weight_map else None
    missing = [k for k in deltas if stored is not None and k not in stored]
    if missing:
        raise KeyError(f"{len(missing)} adapted weights are not in the release, e.g. {missing[:3]}")

    for item in src.iterdir():
        if item.name in shards or item.name.startswith("."):
            continue
        if item.resolve().is_dir():
            shutil.copytree(item.resolve(), out / item.name)
        else:
            shutil.copy(item.resolve(), out / item.name)
    folded = 0
    for shard in shards:
        with safe_open(str(src / shard), framework="pt") as f:
            metadata = f.metadata()
            names = list(f.keys())
            if not any(n in deltas for n in names):
                os.symlink((src / shard).resolve(), out / shard)
                continue
            tensors = {}
            for n in names:
                t = f.get_tensor(n)
                if n in deltas:
                    if tuple(t.shape) != tuple(deltas[n].shape):
                        raise ValueError(f"{n}: release shape {tuple(t.shape)} vs delta {tuple(deltas[n].shape)}")
                    t = (t.float() + deltas[n]).to(t.dtype)
                    folded += 1
                tensors[n] = t
        save_file(tensors, str(out / shard), metadata=metadata)
        del tensors
    if folded != len(deltas):
        raise RuntimeError(f"folded {folded} of {len(deltas)} adapted weights")
    print(f"folded {folded} adapted weights into {out}")


if __name__ == "__main__":
    main()
