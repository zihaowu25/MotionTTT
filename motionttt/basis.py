"""Portable, tensor-only update bases. Training states stay outside the release."""

import json
from pathlib import Path

import numpy as np
import torch

from .config import DIMENSIONS, RANK, file_digest
from .storage import atomic_output


def check_basis(value, backbone):
    if value.shape != (DIMENSIONS[backbone], RANK) or value.dtype != torch.float32:
        raise ValueError(
            f"Expected a float32 {DIMENSIONS[backbone]} x {RANK} basis for {backbone}"
        )
    if not torch.isfinite(value).all():
        raise ValueError("Nonfinite basis")
    return value


def save_basis(path, basis, backbone, metadata, overwrite=False):
    array = check_basis(basis.detach().cpu(), backbone).contiguous().numpy()
    header = dict(metadata, backbone=backbone, format="motionttt.basis.v1")
    with atomic_output(path, overwrite=overwrite) as f:
        np.savez(f, basis=array, metadata=json.dumps(header, allow_nan=False))


def load_basis(path, backbone):
    with np.load(path, allow_pickle=False) as archive:
        header = json.loads(archive["metadata"].item())
        if (
            header.get("format") != "motionttt.basis.v1"
            or header.get("backbone") != backbone
        ):
            raise ValueError("Basis format or backbone mismatch")
        return check_basis(torch.from_numpy(archive["basis"]), backbone)


def export_trained_basis(source, receipt, destination, backbone):
    """Extract a formal, completed Meta basis and discard paths and optimizer state."""
    record = json.loads(Path(receipt).read_text())
    checksum = file_digest(source)
    if not record.get("complete") or checksum != record.get(
        "sha256", record.get("checkpoint_sha256")
    ):
        raise ValueError("Missing completion marker or checkpoint digest mismatch")
    state = torch.load(source, map_location="cpu", weights_only=True)
    if backbone == "genmo":
        binding = state["binding"]
        if (
            not record.get("final")
            or not state.get("final")
            or binding != record.get("binding")
        ):
            raise ValueError(
                "This file is not the final GENMO checkpoint in the receipt"
            )
        updates = state["updates"]
        if (
            updates != record["updates"]
            or binding["outer"]["kind"] != "balanced_hidden_clear"
        ):
            raise ValueError("Expected a balanced GENMO Meta checkpoint")
        seed = binding["seed"]
    else:
        config = state["config"]
        if (
            record.get("debug_only")
            or config != record.get("config")
            or config.get("training_mode") != "meta"
            or state.get("static") is not None
            or state["binding"] != record.get("binding")
        ):
            raise ValueError("Expected a completed DuoMo Meta checkpoint")
        seed = config["seed"]
        updates = record["optimizer_updates"]
        if sum(bool(item["optimizer_updated"]) for item in state["trace"]) != updates:
            raise ValueError("DuoMo update count differs from the completion receipt")
    if updates != 1024:
        raise ValueError("Expected 1024 completed updates")
    save_basis(
        destination,
        state["basis"],
        backbone,
        dict(training_seed=seed, updates=updates, source_sha256=checksum),
    )
