"""Paths and compatibility checks shared by training and evaluation."""

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("ALF_WORK", ROOT / "work")).resolve()
MODELS = {"1.5b": "Qwen2.5-1.5B-Instruct", "7b": "Qwen2.5-7B-Instruct"}


def schedule_path(environment, seed, updates, games=16):
    prefix = "" if environment == "alfworld" else f"webshop-{webshop_profile()}-"
    suffix = "" if games == 16 else f"-games{games}"
    return WORK / "schedules" / f"{prefix}seed-{seed}-{updates}{suffix}.json"


def evaluation_path(environment, split):
    prefix = "" if environment == "alfworld" else f"webshop-{webshop_profile()}-"
    return WORK / "schedules" / f"{prefix}{split}.json"


def webshop_profile():
    profile = os.environ.get("WEBSHOP_PROFILE", "small")
    if profile not in {"small", "full"}:
        raise ValueError("WEBSHOP_PROFILE must be small or full")
    return profile


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weights(path):
    index = path / "model.safetensors.index.json"
    if index.is_file():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        if not names or any(Path(name).name != name or not name.endswith(".safetensors") for name in names):
            raise ValueError(f"Invalid safetensors index: {index}")
    else:
        names = ["model.safetensors"]
    files = [path / name for name in names]
    missing = [item.name for item in files if not item.is_file() or item.stat().st_size == 0]
    if missing:
        raise ValueError(f"Missing model weights in {path}: {', '.join(missing)}")
    return files


def require_dual_gpu():
    import torch

    visible = torch.cuda.device_count()
    if visible != 2:
        raise ValueError(f"Expected two visible CUDA devices in the training environment, found {visible}")


def resolve_model(size, model_path=None):
    name = MODELS[size]
    if model_path is not None:
        path = Path(model_path).expanduser()
        if not path.is_dir():
            raise ValueError(f"MODEL_PATH must be a local model directory: {path}")
    else:
        path = ROOT / "assets" / name
        if not path.is_dir():
            from huggingface_hub import snapshot_download
            try:
                path = Path(snapshot_download(f"Qwen/{name}", local_files_only=True))
            except Exception as exc:
                raise ValueError(f"Stage Qwen/{name} in assets, the HF cache, or MODEL_PATH") from exc
    path = path.resolve()
    for filename in ("config.json", "tokenizer_config.json"):
        if not (path / filename).is_file():
            raise ValueError(f"Missing {filename} in {path}")
    config = json.loads((path / "config.json").read_text())
    expected_width = {"1.5b": 1536, "7b": 3584}[size]
    if config.get("model_type") != "qwen2" or config.get("hidden_size") != expected_width:
        raise ValueError(f"Expected {name} in {path}")
    weights(path)
    return path


def model_sha256(path):
    files = weights(path)
    if len(files) == 1 and files[0].name == "model.safetensors":
        return sha256_file(files[0])
    digest = hashlib.sha256()
    for file in files:
        digest.update(f"{file.name}:{sha256_file(file)}\n".encode())
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-size", choices=MODELS, required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--require-dual-gpu", action="store_true")
    args = parser.parse_args()
    try:
        if args.require_dual_gpu:
            require_dual_gpu()
        print(resolve_model(args.model_size, args.model_path))
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(2, f"{exc}\n")
