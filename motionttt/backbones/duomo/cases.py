"""Read label-free, RGB-derived conditions. Training labels live in separate files."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch


def load_tensors(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _cache(data, device):
    return {
        "batch": {k: v.to(device) for k, v in data["batch"].items()},
        "baseline_mesh": data["baseline_mesh"].to(device),
        "root_weights": data["root_weights"].to(device),
    }


def _legacy_case(path, count):
    bank_path = path / "episode.pt"
    bank = load_tensors(bank_path)
    cache = load_tensors(path / "cache.pt")
    if bank.get("contains_labels") is not False or cache.get("contains_labels") is not False:
        raise ValueError("Inference accepts label-free inputs only")
    digest = hashlib.sha256()
    with bank_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if cache["bank_sha256"] != digest.hexdigest():
        raise ValueError("The cached conditions belong to a different episode")
    branches = cache["caches"]
    return {
        "contains_labels": False,
        "targets": bank["targets"],
        "final": branches["final"],
        "supports": [
            {
                "cache": branches[f"support_{i}"],
                "anchors": item["task"]["context"]["allowed"],
                "target_mask": item["target_mask"],
            }
            for i, item in enumerate(bank["support"][:count])
        ],
    }


def read_case(path, device, count):
    path = Path(path)
    packed = path / "case.pt" if path.is_dir() else path
    if packed.is_file():
        data = load_tensors(packed)
        if data.get("format") != "motionttt.duomo.case.v1":
            raise ValueError(f"Unsupported DuoMo input format in {packed}")
    else:
        data = _legacy_case(path, count)
    if data.get("contains_labels") is not False:
        raise ValueError("Inference accepts label-free inputs only")
    targets = SimpleNamespace(
        **{
            name: data["targets"][name].to(device)
            for name in (
                "frame_ids",
                "K",
                "T_camera_from_world",
                "frame_valid",
                "image_size",
                "uv",
                "confidence",
            )
        }
    )
    branches = [
        {
            "cache": _cache(item["cache"], device),
            "anchors": item["anchors"].to(device),
            "target_mask": item["target_mask"].to(device),
        }
        for item in data["supports"][:count]
    ]
    fallback = data.get("fallback_reason")
    if len(branches) != count:
        fallback = fallback or f"Requested {count} supports, found {len(branches)}"
        branches = []
    return {
        "contains_labels": False,
        "targets": targets,
        "supports": branches,
        "fallback_reason": fallback,
        "final": _cache(data["final"], device),
    }
