"""Portable, label-free GEM episode tensors."""

from pathlib import Path

import torch

from motionttt.ttt.episodic import restrict_recovery_observations


def tensor_tree(value, device="cpu"):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, dict):
        return {k: tensor_tree(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [tensor_tree(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(tensor_tree(v, device) for v in value)
    return value


def load_case(path, supports):
    """Read native cached conditions and keep the requested support prefix."""
    path = Path(path)
    if path.is_dir():
        path = path / "episode.pt"
    episode = torch.load(path, map_location="cpu", weights_only=True)
    if supports < 0:
        raise ValueError("The support count must be nonnegative")
    if episode.get("contains_labels") is not False:
        raise ValueError("GENMO inference requires label-free prepared inputs")
    for role in [episode["final"], *(s["role"] for s in episode["supports"])]:
        batch = role["batch"]
        if role.get("contains_labels") is not False or any(
            k.startswith(("gt_", "smpl_params_")) for k in batch
        ):
            raise ValueError("Unexpected supervision in native inputs")
        if batch["target_x"].count_nonzero() or batch["motion"].count_nonzero():
            raise ValueError("Native motion placeholders must be zero")
    if len(episode["supports"]) < supports and episode["supports"]:
        raise ValueError("Rebuild this episode with the requested number of supports")
    episode = dict(episode, supports=episode["supports"][:supports])
    return restrict_recovery_observations(episode)
