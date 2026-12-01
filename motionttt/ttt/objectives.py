"""Single 2D recovery objective on predeclared targets and visible anchors."""

import torch
from .episodic import AdaptationFailure


def aligned_recovery(
    uv, target, confidence, anchors, erased, image_size, mode="similarity"
):
    if mode not in ("full2d", "translation", "similarity"):
        raise ValueError("Unsupported recovery objective")
    if (anchors & erased).any() or not erased.any():
        raise AdaptationFailure("Overlapping anchors/targets or no targets")
    legal = (
        torch.isfinite(target).all(-1)
        & (target >= 0).all(-1)
        & (target < image_size[:, None]).all(-1)
    )
    if ((anchors | erased) & ~legal).any():
        raise AdaptationFailure(
            "Recovery targets and anchors must lie inside the observed image"
        )
    required = erased if mode == "full2d" else erased | anchors
    if not torch.isfinite(uv[required]).all():
        raise AdaptationFailure("Invalid projection of a fixed target/anchor")
    if mode != "full2d" and (erased.any(-1) & ~anchors.any(-1)).any():
        raise AdaptationFailure("No visible anchor in a target frame")
    x, y = uv / image_size[:, None], target / image_size[:, None]
    scale = torch.ones(len(x), device=x.device)
    if mode == "full2d":
        residual = x - y
    else:
        weights = torch.where(anchors, confidence, torch.zeros_like(confidence))
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        mx = (torch.where(anchors[..., None], x, 0) * weights[..., None]).sum(
            1, keepdim=True
        )
        my = (torch.where(anchors[..., None], y, 0) * weights[..., None]).sum(
            1, keepdim=True
        )
        dx, dy = x - mx, y - my
        if mode == "similarity":
            variance = (torch.where(anchors, dx.square().sum(-1), 0) * weights).sum(-1)
            covariance = (torch.where(anchors, (dx * dy).sum(-1), 0) * weights).sum(-1)
            usable = (anchors.sum(-1) >= 6) & (variance > 1e-8)
            scale = torch.where(
                usable, (covariance / variance.clamp_min(1e-8)).clamp_min(1e-6), scale
            )
        residual = scale[:, None, None] * dx - dy
    loss = (torch.sqrt(residual.square().sum(-1) + 1e-6) - 0.001)[erased].mean()
    return loss, dict(
        targets=int(erased.sum()),
        anchors_min_target_frames=int(anchors[erased.any(-1)].sum(-1).min()),
        scale_min=float(scale.detach().min()),
        scale_max=float(scale.detach().max()),
    )
