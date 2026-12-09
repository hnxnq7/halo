"""Upload a trained model and its SFT data from the "halo-runs" Modal volume to the HuggingFace account of the
"huggingface-secret" token, as PRIVATE repositories (making them public is a separate, deliberate step).

    modal run projects/paper2code/launch/publish_hf.py --run-name sft-rft2 --whoami     # only print the account
    modal run projects/paper2code/launch/publish_hf.py --run-name sft-rft2 \
        --model-repo paper2code-inkling-2-mini --data-repo paper2code-inkling-2-mini-sft

The model is the run's servable release copy (/served/<run>); the dataset is /data/<run>/sft.jsonl. The cards come
from cards/ in this project.
"""
from pathlib import Path

import modal

PROJECT = Path(__file__).resolve().parents[1]
app = modal.App("paper2code-publish")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub[hf_xet]>=0.34")
    .add_local_dir(PROJECT / "cards", "/root/cards")
)


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=[modal.Secret.from_name("huggingface-secret")],
              timeout=6 * 3600, cpu=8, memory=16384)
def publish(run_name: str, model_repo: str, data_repo: str, whoami_only: bool) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    user = api.whoami()["name"]
    if whoami_only:
        return f"token account: {user}"
    model_id, data_id = f"{user}/{model_repo}", f"{user}/{data_repo}"

    api.create_repo(data_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=f"/mnt/halo/data/{run_name}/sft.jsonl", path_in_repo="train.jsonl",
                    repo_id=data_id, repo_type="dataset")
    api.upload_file(path_or_fileobj="/root/cards/dataset_card.txt", path_in_repo="README.md",
                    repo_id=data_id, repo_type="dataset")

    api.create_repo(model_id, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=f"/mnt/halo/served/{run_name}", repo_id=model_id, repo_type="model",
                      ignore_patterns=["README.md", ".*"])
    api.upload_file(path_or_fileobj="/root/cards/model_card.txt", path_in_repo="README.md",
                    repo_id=model_id, repo_type="model")
    return f"private model: https://huggingface.co/{model_id}\nprivate dataset: https://huggingface.co/datasets/{data_id}"


@app.local_entrypoint()
def main(run_name: str = "sft-rft2", model_repo: str = "paper2code-inkling-2-mini",
         data_repo: str = "paper2code-inkling-2-mini-sft", whoami: bool = False) -> None:
    print(publish.remote(run_name, model_repo, data_repo, whoami))
