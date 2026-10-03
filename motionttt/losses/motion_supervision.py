"""Offline-only 3D objectives, kept outside every model and fast-update input."""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import Tensor
from motionttt.contracts import MotionLabels, MotionPrediction, RecoveryTargets
from .observation_recovery import LossBreakdown, weighted_robust_mean


@dataclass(frozen=True)
class SupervisionConfig:
    hidden_weight: float = 1.0
    visible_weight: float = 1.0
    centered_mesh_weight: float = 1.0
    world_mesh_weight: float = 0.0
    root_weight: float = 1.0
    step_weight: float = 1.0
    joint_weight: float = 0.0
    relative_root_weight: float = 0.0
    robust_epsilon: float = 1e-4

    def validate(self):
        for name in ("hidden_weight", "visible_weight", "centered_mesh_weight", "world_mesh_weight",
                     "root_weight", "relative_root_weight", "step_weight", "joint_weight"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not math.isfinite(self.robust_epsilon) or self.robust_epsilon <= 0:
            raise ValueError("Robust smoothing must be finite and positive")
        mesh_weight = (self.hidden_weight + self.visible_weight) * (self.centered_mesh_weight + self.world_mesh_weight)
        if mesh_weight + self.root_weight + self.relative_root_weight + self.step_weight + self.joint_weight <= 0:
            raise ValueError("At least one actually weighted supervised objective is required")
        return self


def _clean_and_check(residual: Tensor, valid: Tensor, description: str) -> Tensor:
    if residual.shape[:-1] != valid.shape:
        raise ValueError(f"{description} validity shape mismatch")
    if bool((valid & ~torch.isfinite(residual).all(-1)).any()):
        raise ValueError(f"{description} contains nonfinite values at valid labels")
    return torch.where(valid[..., None] & torch.isfinite(residual), residual, torch.zeros_like(residual))


def _mesh_terms(pred: MotionPrediction, labels: MotionLabels, mask: Tensor,
                config: SupervisionConfig, frame_valid: Tensor | None = None) -> tuple[dict[str, Tensor], dict[str, int]]:
    if pred.mesh_world.shape != labels.mesh_world.shape or mask.shape != labels.label_valid.shape or mask.dtype != torch.bool:
        raise ValueError("Prediction/label/mask mesh shapes disagree")
    valid = labels.label_valid.detach() & mask.detach()
    if frame_valid is not None:
        valid = valid & frame_valid.detach()[:, None]
    # Clean GT before subtracting a root that may be absent in padded frames.
    gt = labels.mesh_world.detach()
    gt = torch.where(torch.isfinite(gt), gt, torch.zeros_like(gt))
    world_residual = _clean_and_check(pred.mesh_world - gt, valid, "World mesh")
    world, world_count = weighted_robust_mean(world_residual, valid.to(world_residual.dtype), epsilon=config.robust_epsilon)
    centered = world * 0.0
    centered_count = 0
    if config.centered_mesh_weight:
        if labels.root_world is None or labels.root_valid is None:
            raise ValueError("Centered supervision needs explicit roots with the same declared root definition")
        centered_valid = valid & labels.root_valid.detach()[:, None]
        root_gt = labels.root_world.detach()
        root_gt = torch.where(torch.isfinite(root_gt), root_gt, torch.zeros_like(root_gt))
        centered_gt = gt - root_gt[:, None, :]
        residual = _clean_and_check(pred.centered_mesh - centered_gt, centered_valid, "Centered mesh")
        centered, centered_count = weighted_robust_mean(residual, centered_valid.to(residual.dtype), epsilon=config.robust_epsilon)
    return {"world_mesh": world, "centered_mesh": centered}, {"world_mesh": world_count, "centered_mesh": centered_count}


def supervised_motion_loss(pred: MotionPrediction, labels: MotionLabels, hidden: Tensor, visible: Tensor,
                           targets: RecoveryTargets, config: SupervisionConfig | None = None) -> LossBreakdown:
    config = (config or SupervisionConfig()).validate()
    labels.validate()
    if hidden.shape != labels.label_valid.shape or visible.shape != hidden.shape or hidden.dtype != torch.bool or visible.dtype != torch.bool:
        raise ValueError("Hidden and visible groups must be boolean [T,N]")
    if bool((hidden & visible).any()):
        raise ValueError("Hidden and visible supervision groups must be disjoint")
    t = pred.mesh_world.shape[0]
    if targets.frame_valid.shape != (t,):
        raise ValueError("Frame validity disagrees with supervised motion")
    terms: dict[str, Tensor] = {}
    counts: dict[str, int] = {}
    hidden_terms, hidden_counts = _mesh_terms(pred, labels, hidden, config, targets.frame_valid)
    visible_terms, visible_counts = _mesh_terms(pred, labels, visible, config, targets.frame_valid)
    for prefix, values, group_counts in (("hidden", hidden_terms, hidden_counts), ("visible", visible_terms, visible_counts)):
        terms.update({f"{prefix}_{key}": value for key, value in values.items()})
        counts.update({f"{prefix}_{key}": value for key, value in group_counts.items()})
    total = config.hidden_weight * (config.centered_mesh_weight * hidden_terms["centered_mesh"] + config.world_mesh_weight * hidden_terms["world_mesh"])
    total = total + config.visible_weight * (config.centered_mesh_weight * visible_terms["centered_mesh"] + config.world_mesh_weight * visible_terms["world_mesh"])
    zero = total * 0.0
    terms["root"], terms["step"], terms["joint"] = zero, zero, zero
    counts["root"], counts["step"], counts["joint"] = 0, 0, 0
    if config.root_weight or config.relative_root_weight or config.step_weight:
        if labels.root_world is None or labels.root_valid is None:
            raise ValueError("Root/step supervision configured without explicit root labels")
        root_valid = labels.root_valid.detach() & targets.frame_valid.detach()
        root_gt = labels.root_world.detach()
        root_gt = torch.where(torch.isfinite(root_gt), root_gt, torch.zeros_like(root_gt))
        root_residual = _clean_and_check(pred.root_world - root_gt, root_valid, "Root trajectory")
        root_loss, root_count = weighted_robust_mean(root_residual, root_valid.to(root_residual.dtype), epsilon=config.robust_epsilon)
        dt = targets.timestamps[1:].detach() - targets.timestamps[:-1].detach()
        pair_valid = root_valid[1:] & root_valid[:-1] & torch.isfinite(dt) & (dt > 0)
        pair_valid = pair_valid & (targets.frame_ids[1:] == targets.frame_ids[:-1] + 1)
        gt_step = root_gt[1:] - root_gt[:-1]
        step_residual = _clean_and_check(pred.root_step[1:] - gt_step, pair_valid, "Per-frame root displacement")
        step_loss, step_count = weighted_robust_mean(step_residual, pair_valid.to(step_residual.dtype), epsilon=config.robust_epsilon)
        terms["root"], terms["step"] = root_loss, step_loss
        counts["root"], counts["step"] = root_count, step_count
        total = total + config.root_weight * root_loss + config.step_weight * step_loss
        if config.relative_root_weight:
            valid_indices=torch.nonzero(root_valid).flatten()
            if not len(valid_indices):raise ValueError("Relative root supervision needs a valid anchor")
            anchor=valid_indices[0]
            residual=_clean_and_check((pred.root_world-pred.root_world[anchor])-(root_gt-root_gt[anchor]),root_valid,"Relative root trajectory")
            relative,count=weighted_robust_mean(residual,root_valid.to(residual.dtype),epsilon=config.robust_epsilon)
            terms["relative_root"],counts["relative_root"]=relative,count
            total=total+config.relative_root_weight*relative
    if config.joint_weight:
        if pred.joints_world is None or labels.joints_world is None or labels.joint_valid is None:
            raise ValueError("Joint supervision requires matching predicted/labelled joint definitions")
        joint_valid = labels.joint_valid.detach() & targets.frame_valid.detach()[:, None]
        residual = _clean_and_check(pred.joints_world - labels.joints_world.detach(), joint_valid, "World joints")
        joint, count = weighted_robust_mean(residual, joint_valid.to(residual.dtype), epsilon=config.robust_epsilon)
        terms["joint"], counts["joint"] = joint, count
        total = total + config.joint_weight * joint
    contributing = 0
    for group, group_weight in (("hidden", config.hidden_weight), ("visible", config.visible_weight)):
        if group_weight:
            if config.centered_mesh_weight:
                contributing += counts[f"{group}_centered_mesh"]
            if config.world_mesh_weight:
                contributing += counts[f"{group}_world_mesh"]
    if config.root_weight:
        contributing += counts["root"]
    if config.relative_root_weight:
        contributing += counts["relative_root"]
    if config.step_weight:
        contributing += counts["step"]
    if config.joint_weight:
        contributing += counts["joint"]
    if not contributing:
        raise ValueError("No valid labels in any configured supervised objective")
    return LossBreakdown(total, terms, counts)


def query_3d_loss(pred: MotionPrediction, labels: MotionLabels, mask: Tensor,
                  config: SupervisionConfig | None = None) -> LossBreakdown:
    """Independent V regional supervision; labels never enter fast-state selection."""
    config = (config or SupervisionConfig()).validate()
    labels.validate()
    terms, counts = _mesh_terms(pred, labels, mask, config)
    contributing = (counts["centered_mesh"] if config.centered_mesh_weight else 0) + (counts["world_mesh"] if config.world_mesh_weight else 0)
    if not contributing:
        raise ValueError("No valid 3D query targets in the configured mesh objectives")
    total = config.centered_mesh_weight * terms["centered_mesh"] + config.world_mesh_weight * terms["world_mesh"]
    return LossBreakdown(total, terms, counts)
