"""Calibrated fixed-target recovery in the original image coordinate system."""

import torch
from torch import Tensor
from motionttt.ttt.episodic import AdaptationFailure


def project_world(
    mesh_world: Tensor, targets, *, minimum_depth: float = 1e-5
) -> tuple[Tensor, Tensor, Tensor]:
    """Project with fixed world-to-camera matrices; return UV/depth/legal mask."""
    if mesh_world.ndim != 3 or mesh_world.shape[-1] != 3:
        raise ValueError("mesh_world must be [T,N,3]")
    t = mesh_world.shape[0]
    if targets.K.shape != (t, 3, 3) or targets.T_camera_from_world.shape != (t, 4, 4):
        raise ValueError("Camera arrays disagree with motion frames")
    dtype = mesh_world.dtype
    transform = targets.T_camera_from_world.detach().to(dtype)
    k = targets.K.detach().to(dtype)
    calibration_finite = torch.isfinite(transform).all((-1, -2)) & torch.isfinite(k).all((-1, -2))
    transform = torch.where(torch.isfinite(transform), transform, torch.zeros_like(transform))
    k = torch.where(torch.isfinite(k), k, torch.zeros_like(k))
    point_finite = torch.isfinite(mesh_world).all(-1)
    points = torch.where(torch.isfinite(mesh_world), mesh_world, torch.zeros_like(mesh_world))
    camera = torch.einsum("tij,tnj->tni", transform[:, :3, :3], points) + transform[:, None, :3, 3]
    depth = camera[..., 2]
    projected = torch.einsum("tij,tnj->tni", k, camera)
    denominator = projected[..., 2]
    legal = point_finite & calibration_finite[:, None] & torch.isfinite(projected).all(-1)
    legal = legal & (depth > minimum_depth) & (denominator.abs() > minimum_depth)
    safe_denominator = torch.where(legal, denominator, torch.ones_like(denominator))
    uv = projected[..., :2] / safe_denominator[..., None]
    uv = torch.where(legal[..., None], uv, torch.zeros_like(uv))
    return uv, depth, legal


def recovery_residual(prediction, targets, anchors, target_mask, mode="similarity"):
    if mode not in ("full2d", "translation", "similarity"):
        raise ValueError("Unknown recovery objective")
    uv, _, legal = project_world(prediction.mesh_world, targets)
    mask = target_mask & targets.frame_valid[:, None]
    anchors = anchors & targets.frame_valid[:, None]
    if not mask.any() or (mask & anchors).any():
        raise AdaptationFailure("Empty targets or targets reused as anchors")
    required = mask if mode == "full2d" else mask | anchors
    if mode != "full2d" and ((mask.any(-1)) & ~anchors.any(-1)).any():
        raise AdaptationFailure("No visible anchors in a target frame")
    if (required & ~legal).any():
        raise AdaptationFailure("A fixed target/anchor has an illegal projection")
    x = uv / targets.image_size[:, None, :]
    y = targets.uv / targets.image_size[:, None, :]
    scale = torch.ones(len(x), device=x.device)
    if mode == "full2d":
        residual = x - y
    else:
        weights = torch.where(anchors, targets.confidence, torch.zeros_like(targets.confidence))
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        mx = (torch.where(anchors[..., None], x, torch.zeros_like(x)) * weights[..., None]).sum(
            1, keepdim=True
        )
        my = (torch.where(anchors[..., None], y, torch.zeros_like(y)) * weights[..., None]).sum(
            1, keepdim=True
        )
        dx, dy = x - mx, y - my
        if mode == "similarity":
            var = (torch.where(anchors, dx.square().sum(-1), torch.zeros_like(weights)) * weights).sum(
                -1
            )
            cov = (torch.where(anchors, (dx * dy).sum(-1), torch.zeros_like(weights)) * weights).sum(-1)
            usable = (anchors.sum(-1) >= 6) & (var > 1e-8)
            scale = torch.where(usable, (cov / var.clamp_min(1e-8)).clamp_min(1e-6), scale)
        residual = dx * scale[:, None, None] - dy
    loss = (torch.sqrt(residual.square().sum(-1) + 1e-6) - 0.001)[mask].mean()
    if not torch.isfinite(loss):
        raise AdaptationFailure("Nonfinite observation loss")
    return loss, {
        "targets": int(mask.sum()),
        "anchors_min": int(anchors.sum(-1).min()),
        "scale_min": float(scale.detach().min()),
        "scale_max": float(scale.detach().max()),
    }
