"""Offline GRPO round on Modal: sample from a model, score against hidden tests, train LoRA, merge.

Run from the repository root, after train_sft.py:
    modal run projects/paper2code/launch/grpo.py --policy /mnt/halo/checkpoints/sft-v1/merged --run-name grpo-v1
    modal run projects/paper2code/launch/grpo.py ... --only-sample      # build and inspect the scored data first

1. sample: serve the policy on Halo's Inkling 2 vLLM image, draw k completions for every implement prompt
   (the eval prompt plus paraphrases) and score each by the mean fraction of hidden tests it passes on fresh
   seeds the training data never used; groups where every completion scores the same are dropped (no signal);
2. train: offline GRPO with LoRA from configs/offline-grpo-inkling2-mini-lora.yaml;
3. merge the adapter into the policy at /checkpoints/<run>/merged for serve_eval.py.
"""
from pathlib import Path

import modal

PROJECT = Path(__file__).resolve().parents[1]
REMOTE_PROJECT = "/workspace/projects/paper2code"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.34.0rc1.dev1133"

app = modal.App("paper2code-grpo")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

sample_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' pyyaml einops")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/halo/hf"})
    .add_local_dir(PROJECT, REMOTE_PROJECT, ignore=["**/__pycache__", "**/.pytest_cache"])
)
train_image = (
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

SCORE_SEEDS = (1001, 1002)  # fresh test inputs: SFT and eval items use other seeds


@app.function(image=sample_image, gpu="H200", volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=4 * 3600, cpu=16)
def sample_and_score(policy: str, run_name: str, k: int, temperature: float, max_tokens: int,
                     rft_per_prompt: int = 2) -> str:
    import concurrent.futures as cf
    import json
    import sys
    import urllib.request

    import yaml

    sys.path.insert(0, REMOTE_PROJECT)
    sys.path.insert(0, f"{REMOTE_PROJECT}/launch")
    from harness.sandbox import run_candidate
    from pipeline.build_item import build
    from pipeline.build_sft import implement_rows
    from prompts import extract_code
    from vllm_server import URL, start_vllm

    specs = [yaml.safe_load(p.read_text()) for p in sorted(Path(f"{REMOTE_PROJECT}/data/specs").glob("*.yaml"))
             if not p.stem.startswith("example-")]
    prompts = []
    for spec in specs:
        items = [build(spec, seed=s) for s in SCORE_SEEDS]
        for row in implement_rows(spec):
            prompts.append((spec["id"], row["messages"][:-1], items))
    print(f"{len(prompts)} prompts from {len(specs)} specs, k={k}")

    server = start_vllm(policy, "policy")

    def sample(messages):
        body = json.dumps({"model": "policy", "messages": messages, "n": k, "temperature": temperature,
                           "max_tokens": max_tokens}).encode()
        req = urllib.request.Request(f"{URL}/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            choices = json.load(r)["choices"]
        # Keep the reasoning: the model thinks before it answers, and training on the answer alone teaches it to
        # skip (or never close) its thinking, which costs more than it gains.
        return [{"content": c["message"].get("content") or "",
                 "reasoning_content": c["message"].get("reasoning_content") or c["message"].get("reasoning") or "",
                 "finish": c.get("finish_reason")} for c in choices]

    with cf.ThreadPoolExecutor(16) as ex:
        samples = list(ex.map(lambda p: sample(p[1]), prompts))
    server.terminate()

    def score(args):
        completion, items = args
        if completion["finish"] != "stop":
            return 0.0
        code = extract_code(completion["content"])
        return sum(run_candidate(code, it).frac for it in items) / len(items)

    out_dir = Path(f"/mnt/halo/data/{run_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, kept, all_rewards = [], 0, []
    with cf.ThreadPoolExecutor(16) as ex:
        for (spec_id, messages, items), completions in zip(prompts, samples):
            rewards = list(ex.map(score, [(c, items) for c in completions]))
            all_rewards += rewards
            rows.append({"spec": spec_id, "prompt": messages, "rewards": rewards,
                         "completions": [[{"role": "assistant", "content": c["content"],
                                           "reasoning_content": c["reasoning_content"]}] for c in completions]})
    (out_dir / "grpo_all.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    useful = [r for r in rows if max(r["rewards"]) > min(r["rewards"])]
    kept = len(useful)
    (out_dir / "grpo.jsonl").write_text("\n".join(json.dumps({k_: r[k_] for k_ in ("prompt", "completions", "rewards")})
                                                  for r in useful) + "\n")
    # Rejection-sampled SFT rows: up to `rft_per_prompt` distinct completions per prompt that pass every test.
    rft = []
    for r in rows:
        seen = set()
        for c, reward in zip(r["completions"], r["rewards"]):
            msg = c[0]
            if reward == 1.0 and msg["content"] not in seen and len(msg["reasoning_content"]) + len(msg["content"]) < 20000:
                seen.add(msg["content"])
                rft.append({"messages": r["prompt"] + [msg], "source": f"rft:{r['spec']}"})
                if len(seen) == rft_per_prompt:
                    break
    (out_dir / "rft.jsonl").write_text("\n".join(json.dumps(x) for x in rft) + "\n")
    volume.commit()
    mean = sum(all_rewards) / max(len(all_rewards), 1)
    solved = sum(1 for r in rows if max(r["rewards"]) == 1.0) / max(len(rows), 1)
    return json.dumps({"groups": len(rows), "groups_with_signal": kept, "rft_rows": len(rft), "mean_reward": round(mean, 4),
                       "frac_prompts_with_a_full_pass": round(solved, 4)})


@app.function(image=train_image, gpu="H200", volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=6 * 3600)
def train_and_merge(policy: str, run_name: str, learning_rate: float, epochs: float) -> str:
    import os
    import subprocess

    import yaml

    os.chdir("/workspace")
    cfg = yaml.safe_load(Path(f"{REMOTE_PROJECT}/configs/offline-grpo-inkling2-mini-lora.yaml").read_text())
    out = Path(f"/mnt/halo/checkpoints/{run_name}")
    cfg.update({"learning_rate": learning_rate, "num_train_epochs": epochs})
    cfg_path = Path(f"/mnt/halo/data/{run_name}/offline-grpo.yaml")
    cfg_path.write_text(yaml.safe_dump(dict(cfg, model_name_or_path=policy, output_dir=str(out),
                                            dataset=[f"/mnt/halo/data/{run_name}/grpo.jsonl"])))
    result = subprocess.run(["halo", "launch", "grpo/offline", str(cfg_path), "--nproc", "1"])
    volume.commit()
    if result.returncode != 0:
        return f"training failed with return code {result.returncode}"
    adapters = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    adapter = adapters[-1] if adapters else out
    merged = out / "merged"
    subprocess.run(["halo", "run", "merge-peft-adapters", "--adapter_dir", str(adapter), "--output_dir", str(merged)],
                   check=True)
    volume.commit()
    return f"adapter: {adapter}\nmerged: {merged}"


@app.function(image=modal.Image.debian_slim(python_version="3.12"), timeout=24 * 3600)
def run_all(policy: str, run_name: str, k: int, temperature: float, max_tokens: int, learning_rate: float,
            epochs: float, only_sample: bool, skip_sample: bool) -> str:
    """Run the whole job in the cloud, so `modal run --detach` survives the local client exiting."""
    out = [] if skip_sample else [sample_and_score.remote(policy, run_name, k, temperature, max_tokens)]
    if not only_sample:
        out.append(train_and_merge.remote(policy, run_name, learning_rate, epochs))
    return "\n".join(out)


@app.local_entrypoint()
def main(policy: str = "thinkingmachines/Inkling-2-Mini", run_name: str = "grpo-v1", k: int = 8,
         temperature: float = 1.0, max_tokens: int = 6144, learning_rate: float = 2e-5, epochs: float = 2.0,
         only_sample: bool = False, skip_sample: bool = False) -> None:
    print(run_all.spawn(policy, run_name, k, temperature, max_tokens, learning_rate, epochs, only_sample,
                         skip_sample))
    if not only_sample:
        print(f"\nnext: modal run projects/paper2code/launch/serve_eval.py "
              f"--model /mnt/halo/checkpoints/{run_name}/merged --served-name {run_name}")
