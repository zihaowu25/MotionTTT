"""Frame-matched, root-centered full-surface errors on controlled RGB occlusions."""

import json

import numpy as np

from .storage import atomic_output


def mesh_errors(prediction, truth):
    """All coordinates are world-space meters. Camera extrinsics map world to camera."""
    ids = np.asarray(prediction["frame_ids"])
    if (
        ids.ndim != 1
        or len(ids) == 0
        or ids.dtype.kind not in "ui"
        or np.any(ids[1:] <= ids[:-1])
        or not np.array_equal(ids, truth["frame_ids"])
    ):
        raise ValueError(
            "Prediction and ground truth must cover the same ordered frame IDs"
        )
    pred = np.asarray(prediction["vertices_world"], dtype=np.float64)
    gt = np.asarray(truth["vertices_world"], dtype=np.float64)
    if pred.shape != gt.shape or gt.ndim != 3 or gt.shape != (len(ids), gt.shape[1], 3):
        raise ValueError("Surface topology or frame count mismatch")
    if not np.isfinite(pred).all():
        raise ValueError("Invalid prediction")
    weights = np.asarray(truth["pelvis_weights"], dtype=np.float64)
    if weights.shape != (gt.shape[1],) or not np.isclose(weights.sum(), 1.0, atol=1e-6):
        raise ValueError("Provide the unit-sum pelvis regressor for this mesh")
    valid = np.asarray(truth["valid"], dtype=bool)
    if valid.shape == (len(ids),):
        valid = np.broadcast_to(valid[:, None], gt.shape[:2])
    if valid.shape != gt.shape[:2] or not np.isfinite(gt[valid]).all():
        raise ValueError("Invalid full-mesh label domain")
    used = np.flatnonzero(weights)
    active = valid.any(1)
    if not np.isfinite(gt[active][:, used]).all():
        raise ValueError("Pelvis cannot be regressed on a labeled frame")
    # Center each body independently, using only the nonzero regression coefficients.
    delta = pred - gt
    root_delta = np.einsum("v,tvc->tc", weights[used], delta[:, used])
    error = 1000.0 * np.linalg.norm(delta - root_delta[:, None], axis=-1)
    mask = np.asarray(truth["deployment_mask"])
    if mask.dtype != np.bool_ or mask.ndim != 3 or mask.shape[0] != len(ids):
        raise ValueError("Expected a boolean [T,H,W] deployment raster")
    camera = np.broadcast_to(truth["T_camera_from_world"], (len(ids), 4, 4))
    intrinsics = np.broadcast_to(truth["K"], (len(ids), 3, 3))
    if not np.isfinite(camera).all() or not np.isfinite(intrinsics).all():
        raise ValueError("Nonfinite camera calibration")
    xyz = np.einsum("tij,tnj->tni", camera[:, :3, :3], gt) + camera[:, None, :3, 3]
    h = np.einsum("tij,tnj->tni", intrinsics, xyz)
    with np.errstate(invalid="ignore", divide="ignore"):
        uv = h[..., :2] / h[..., 2:3]
    height, width = mask.shape[1:]
    legal = valid & (xyz[..., 2] > 0.01) & np.isfinite(uv).all(-1)
    legal &= (
        (uv[..., 0] >= 0)
        & (uv[..., 0] < width)
        & (uv[..., 1] >= 0)
        & (uv[..., 1] < height)
    )
    t, v = np.nonzero(legal)
    pixels = np.floor(uv[t, v]).astype(np.int64)
    hidden = np.zeros_like(legal)
    hidden[t, v] = mask[t, pixels[:, 1], pixels[:, 0]]
    result = {}
    for name, region in (
        ("hidden", hidden),
        ("clear", legal & ~hidden),
        ("all", valid),
    ):
        count = int(region.sum())
        result[name] = dict(
            vertices=count, pve_mm=float(error[region].mean()) if count else None
        )
    return result


def evaluate(pred_path, labels_path, output):
    with (
        np.load(pred_path, allow_pickle=False) as pred,
        np.load(labels_path, allow_pickle=False) as gt,
    ):
        metrics = mesh_errors(pred, gt)
    with atomic_output(output) as f:
        f.write(json.dumps(metrics, indent=2, allow_nan=False).encode() + b"\n")
    return metrics
