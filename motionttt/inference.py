"""Reconstruct one clip and seal its geometry together with the update status."""

import json
from pathlib import Path

import numpy as np

from .basis import load_basis
from .config import backend_for, file_digest, load_config
from .storage import atomic_output


def reconstruct(
    config_path, case, output, mode, checkpoint=None, supports=2, steps=3, device="cuda"
):
    config = load_config(config_path)
    if mode not in {"frozen", "fixed", "meta"} or (mode == "meta") != (
        checkpoint is not None
    ):
        raise ValueError("Supply a trained basis only in meta mode")
    if supports < 1 or steps < 0:
        raise ValueError("Expected positive support count and nonnegative update count")
    if Path(output).exists():
        raise FileExistsError(output)
    basis = load_basis(checkpoint, config["backbone"]) if checkpoint else None
    model = backend_for(config, device)
    try:
        prediction, details = model.infer(
            Path(case), mode, basis, supports, 0 if mode == "frozen" else steps
        )
    finally:
        model.close()
    vertices = np.asarray(prediction["vertices_world"])
    root = np.asarray(prediction["root_world"])
    frames = np.asarray(prediction["frame_ids"])
    if (
        frames.ndim != 1
        or len(frames) == 0
        or frames.dtype.kind not in "ui"
        or np.any(frames[1:] <= frames[:-1])
        or root.shape != (len(frames), 3)
        or vertices.ndim != 3
        or vertices.shape[1] == 0
        or vertices.shape[::2] != (len(frames), 3)
        or not np.isfinite(root).all()
        or not np.isfinite(vertices).all()
    ):
        raise ValueError("Invalid prediction shape or nonfinite geometry")
    record = dict(
        details,
        backbone=config["backbone"],
        mode=mode,
        requested_supports=supports,
        requested_updates=0 if mode == "frozen" else steps,
        basis_sha256=file_digest(checkpoint) if checkpoint else None,
    )
    with atomic_output(output) as f:
        np.savez_compressed(
            f, **prediction, metadata=json.dumps(record, allow_nan=False)
        )
    return record
