"""Resolve user-supplied paths relative to their JSON configuration."""

import hashlib
import importlib
import json
import os
from pathlib import Path

DIMENSIONS = {"duomo": 512, "genmo": 1024}
RANK = 96


def resolve_path(value, directory):
    path = Path(os.path.expandvars(value)).expanduser()
    return (directory / path).resolve()


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    if config.get("backbone") not in DIMENSIONS:
        raise ValueError("Choose duomo or genmo for backbone")
    if not isinstance(config.get("paths"), dict):
        raise ValueError("Provide a JSON object of asset paths")
    config["paths"] = {
        name: str(resolve_path(value, path.parent))
        for name, value in config["paths"].items()
    }
    return config


def backend_for(config, device):
    import torch

    # The trained bases use FP32 in the denoiser and in the inner loop.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    module = importlib.import_module(
        "motionttt.backbones." + config["backbone"] + ".api"
    )
    return module.Backend(config, device)


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()
