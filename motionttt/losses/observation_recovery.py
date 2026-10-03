"""Fixed reliable-observation objectives; no training labels enter this module."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping
import torch
from torch import Tensor
from motionttt.contracts import MotionPrediction, RecoveryTargets
from motionttt.models.fast_weights import relative_weight_distance


class InvalidRecoveryTask(ValueError):
    """No usable main target, or an invalid prediction at fixed usable evidence."""


@dataclass(frozen=True)
class LossBreakdown:
    total: Tensor
    terms: dict[str, Tensor]
    counts: dict[str, int]


@dataclass(frozen=True)
class RecoveryLossConfig:
    motion_weight: float = 0.1
    keep_weight: float = 0.1
    trust_weight: float = 0.001
    robust_epsilon: float = 0.001
    minimum_depth: float = 1e-5
    projection_mode: str = "absolute"
    minimum_anchor_points: int = 3

    def validate(self):
        if self.projection_mode not in ("absolute", "relative") or self.minimum_anchor_points < 1:
            raise ValueError("Invalid projection mode or anchor count")
        for name in ("motion_weight", "keep_weight", "trust_weight"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.robust_epsilon <= 0 or not math.isfinite(self.robust_epsilon) or self.minimum_depth <= 0 or not math.isfinite(self.minimum_depth):
            raise ValueError("Robust smoothing and minimum depth must be finite and positive")
        return self


def weighted_robust_mean(residual: Tensor, weights: Tensor, *, epsilon: float = 1e-3,
                         required: bool = False) -> tuple[Tensor, int]:
    """Smooth vector Charbonnier mean; NaNs are replaced before arithmetic."""
    if residual.shape[:-1] != weights.shape:
        raise ValueError("Residual and weight dimensions disagree")
    fixed = weights.detach()
    usable = torch.isfinite(fixed) & (fixed > 0)
    count = int(usable.sum())
    if required and not count:
        raise InvalidRecoveryTask("Main recovery mask has no finite positive observation weight")
    if bool((usable & ~torch.isfinite(residual).all(-1)).any()):
        raise ValueError("Nonfinite residual in a positive-weight loss target")
    clean = torch.where(usable[..., None] & torch.isfinite(residual), residual, torch.zeros_like(residual))
    robust = torch.sqrt(clean.square().sum(-1) + epsilon * epsilon) - epsilon
    safe_weights = torch.where(usable, fixed, torch.zeros_like(fixed))
    if not count:
        return clean.sum() * 0.0, 0
    return (robust * safe_weights).sum() / safe_weights.sum(), count


def project_world(mesh_world: Tensor, targets: RecoveryTargets, *, minimum_depth: float = 1e-5) -> tuple[Tensor, Tensor, Tensor]:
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


def normalized_projection(prediction: MotionPrediction, targets: RecoveryTargets, *, minimum_depth: float = 1e-5) -> tuple[Tensor, Tensor, Tensor]:
    uv, depth, legal = project_world(prediction.mesh_world, targets, minimum_depth=minimum_depth)
    size = targets.image_size.detach().to(uv.dtype)
    if size.shape != (uv.shape[0], 2):
        raise ValueError("image_size must be [T,2]")
    good_size = torch.isfinite(size).all(-1) & (size > 0).all(-1)
    safe_size = torch.where(torch.isfinite(size) & (size > 0), size, torch.ones_like(size))
    return uv / safe_size[:, None, :], depth, legal & good_size[:, None]


def _fixed_targets(targets: RecoveryTargets, dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor]:
    uv = targets.uv.detach().to(dtype)
    confidence = targets.confidence.detach().to(dtype)
    size = targets.image_size.detach().to(dtype)
    if uv.ndim != 3 or uv.shape[-1] != 2 or confidence.shape != uv.shape[:-1]:
        raise ValueError("Recovery target arrays have inconsistent shapes")
    if size.shape != (uv.shape[0], 2) or targets.frame_valid.shape != (uv.shape[0],):
        raise ValueError("Recovery frame metadata has inconsistent shapes")
    valid_size = torch.isfinite(size).all(-1) & (size > 0).all(-1)
    valid = torch.isfinite(uv).all(-1) & torch.isfinite(confidence) & (confidence > 0)
    valid = valid & valid_size[:, None] & targets.frame_valid.detach()[:, None]
    if bool(((confidence[torch.isfinite(confidence)] < 0) | (confidence[torch.isfinite(confidence)] > 1)).any()):
        raise ValueError("Fixed confidence must be normalized to [0,1]")
    safe_size = torch.where(torch.isfinite(size) & (size > 0), size, torch.ones_like(size))
    uv = torch.where(valid[..., None], uv, torch.zeros_like(uv)) / safe_size[:, None, :]
    confidence = torch.where(valid, confidence, torch.zeros_like(confidence))
    return uv, confidence, valid


def _validate_masks(A: Tensor, M: Tensor, shape) -> None:
    if A.shape != shape or M.shape != shape or A.dtype != torch.bool or M.dtype != torch.bool:
        raise ValueError("A and M must be boolean [T,N] masks")
    if bool((M & ~A).any()):
        raise ValueError("M must be a subset of A")



def relative_coordinates(uv, target_uv, confidence, anchors, legal, config):
    """Subtract a common fixed kept-point centroid; no missing target is an anchor."""
    fixed = anchors.detach() & (confidence > 0)
    usable_frames = fixed.sum(-1) >= config.minimum_anchor_points
    if bool((fixed & ~legal).any()):
        raise InvalidRecoveryTask("Invalid projection at fixed kept anchors")
    weights = confidence.detach() * fixed
    denom = weights.sum(-1).clamp_min(1e-12)[:, None, None]
    pred_center = (uv * weights[..., None]).sum(1, keepdim=True) / denom
    target_center = (target_uv * weights[..., None]).sum(1, keepdim=True) / denom
    return uv - pred_center, target_uv - target_center, usable_frames

def observation_recovery_score(prediction: MotionPrediction, targets: RecoveryTargets, mask: Tensor,
                               config: RecoveryLossConfig | None = None, *, anchor_mask: Tensor | None = None) -> LossBreakdown:
    """Fixed independent 2D score, useful for V selection without labels."""
    config = (config or RecoveryLossConfig()).validate()
    target_uv, confidence, fixed_valid = _fixed_targets(targets, prediction.mesh_world.dtype)
    if mask.shape != confidence.shape or mask.dtype != torch.bool:
        raise ValueError("Check mask must be boolean [T,N]")
    active = mask.detach() & fixed_valid
    uv, _, legal = normalized_projection(prediction, targets, minimum_depth=config.minimum_depth)
    if bool((active & ~legal).any()):
        raise InvalidRecoveryTask("Prediction has nonfinite coordinates or nonpositive depth at fixed check targets")
    if config.projection_mode == "relative":
        if anchor_mask is None or anchor_mask.shape != mask.shape or anchor_mask.dtype != torch.bool:
            raise ValueError("Relative score requires fixed anchor_mask")
        uv, target_uv, frames = relative_coordinates(uv, target_uv, confidence,
            anchor_mask & fixed_valid, legal, config)
        active = active & frames[:, None]
    loss, count = weighted_robust_mean(uv - target_uv, confidence * active, epsilon=config.robust_epsilon, required=True)
    return LossBreakdown(loss, {"recovery": loss}, {"recovery": count})


def self_supervised_loss(pred: MotionPrediction, targets: RecoveryTargets, A: Tensor, M: Tensor,
                         W: Mapping[str, Tensor], W0: Mapping[str, Tensor],
                         config: RecoveryLossConfig | None = None) -> LossBreakdown:
    config = (config or RecoveryLossConfig()).validate()
    target_uv, confidence, fixed_valid = _fixed_targets(targets, pred.mesh_world.dtype)
    _validate_masks(A, M, confidence.shape)
    active_A = A.detach() & fixed_valid
    active_M = M.detach() & active_A
    uv, _, legal = normalized_projection(pred, targets, minimum_depth=config.minimum_depth)
    if bool((active_A & ~legal).any()):
        raise InvalidRecoveryTask("Prediction has nonfinite coordinates or nonpositive depth at fixed reliable evidence")
    anchor_frames = torch.ones(len(uv), dtype=torch.bool, device=uv.device)
    if config.projection_mode == "relative":
        uv, target_uv, anchor_frames = relative_coordinates(uv, target_uv, confidence,
            active_A & ~M.detach(), legal, config)
        active_A = active_A & anchor_frames[:, None]
        active_M = active_M & anchor_frames[:, None]
    # Explicit substitution prevents invalid unobserved coordinates from entering
    # either the residual or the temporal derivative before masking.
    uv = torch.where(active_A[..., None], uv, torch.zeros_like(uv))
    target_uv = torch.where(active_A[..., None], target_uv, torch.zeros_like(target_uv))
    mask_loss, mask_count = weighted_robust_mean(uv - target_uv, confidence * active_M,
                                               epsilon=config.robust_epsilon, required=True)
    keep = active_A & ~M.detach()
    keep_loss, keep_count = weighted_robust_mean(uv - target_uv, confidence * keep, epsilon=config.robust_epsilon)
    times = targets.timestamps.detach()
    if times.shape != (uv.shape[0],) or targets.frame_ids.shape != times.shape:
        raise ValueError("Time/frame indices disagree with recovery targets")
    actual_dt = times[1:] - times[:-1]
    time_valid = torch.isfinite(actual_dt) & (actual_dt > 0)
    adjacent = targets.frame_ids[1:] == targets.frame_ids[:-1] + 1
    pair = active_A[:-1] & active_A[1:] & (active_M[:-1] | active_M[1:])
    pair = pair & time_valid[:, None] & adjacent[:, None]
    # Use actual double-precision time differences, converted only after subtraction.
    dt = torch.where(time_valid, actual_dt, torch.ones_like(actual_dt)).to(uv.dtype)
    pred_motion = (uv[1:] - uv[:-1]) / dt[:, None, None]
    observed_motion = (target_uv[1:] - target_uv[:-1]) / dt[:, None, None]
    pair_confidence = torch.minimum(confidence[:-1], confidence[1:])
    motion_loss, motion_count = weighted_robust_mean(pred_motion - observed_motion, pair_confidence * pair,
                                                   epsilon=config.robust_epsilon)
    trust_loss = relative_weight_distance(W, W0)
    total = mask_loss + config.motion_weight * motion_loss + config.keep_weight * keep_loss + config.trust_weight * trust_loss
    return LossBreakdown(total, {"mask": mask_loss, "keep": keep_loss, "motion": motion_loss, "trust": trust_loss},
                         {"mask": mask_count, "keep": keep_count, "motion": motion_count})
