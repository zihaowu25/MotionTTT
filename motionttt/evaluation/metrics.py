"""Label-only 3D evaluation, with independent global and aligned metrics."""
import torch


def _mean_error(prediction, target, valid, scale=1000.):
    if prediction.shape != target.shape or valid.shape != prediction.shape[:-1]:
        raise ValueError("Metric prediction, target and mask dimensions disagree")
    count = int(valid.sum().item())
    if not count:
        return None, 0
    if not bool(torch.isfinite(prediction[valid]).all()) or not bool(torch.isfinite(target[valid]).all()):
        raise ValueError("Nonfinite values at valid evaluation positions")
    return float(torch.linalg.vector_norm(prediction[valid] - target[valid], dim=-1).mean().item() * scale), count


def _supported_mask(point_mask, regressor):
    support = regressor.abs() > 1e-8
    unsupported = (~point_mask).float() @ support.float().T
    return (unsupported == 0) & support.any(dim=1)[None, :]


def _temporal_errors(prediction, target, valid, obs):
    """Differences only across adjacent real source frames and positive real dt."""
    t = len(prediction)
    shape = valid.shape[1:]
    if t < 2:
        return ((None, 0), (None, 0))
    real = obs.frame_valid
    dt = obs.timestamps[1:] - obs.timestamps[:-1]
    adjacency = (obs.frame_ids[1:] - obs.frame_ids[:-1]) == 1
    pair = real[:-1] & real[1:] & adjacency & torch.isfinite(dt) & (dt > 0)
    expand = (t - 1,) + (1,) * len(shape)
    pair_points = valid[:-1] & valid[1:] & pair.reshape(expand)
    safe_dt = torch.where(pair, dt, torch.ones_like(dt)).to(prediction.dtype)
    safe_pred = torch.where(valid[..., None], prediction, torch.zeros_like(prediction))
    safe_gt = torch.where(valid[..., None], target, torch.zeros_like(target))
    denominator = safe_dt.reshape((t - 1,) + (1,) * (prediction.ndim - 1))
    pred_velocity = (safe_pred[1:] - safe_pred[:-1]) / denominator
    gt_velocity = (safe_gt[1:] - safe_gt[:-1]) / denominator
    velocity = _mean_error(pred_velocity, gt_velocity, pair_points)
    if t < 3:
        return velocity, (None, 0)
    triple_points = pair_points[:-1] & pair_points[1:]
    acceleration_dt = (safe_dt[:-1] + safe_dt[1:]) * .5
    acceleration_denominator = acceleration_dt.reshape((t - 2,) + (1,) * (prediction.ndim - 1))
    pred_acceleration = (pred_velocity[1:] - pred_velocity[:-1]) / acceleration_denominator
    gt_acceleration = (gt_velocity[1:] - gt_velocity[:-1]) / acceleration_denominator
    return velocity, _mean_error(pred_acceleration, gt_acceleration, triple_points)


def _pa_error(prediction, target, valid):
    """Per-frame similarity alignment; reported in addition to global error."""
    total, points = 0., 0
    for frame in range(len(prediction)):
        keep = valid[frame]
        if int(keep.sum()) < 3:
            continue
        x, y = prediction[frame, keep].double(), target[frame, keep].double()
        if not bool(torch.isfinite(x).all() and torch.isfinite(y).all()):
            raise ValueError("Nonfinite valid points in PA evaluation")
        xmean, ymean = x.mean(0), y.mean(0)
        x, y = x - xmean, y - ymean
        denominator = (x * x).sum()
        if float(denominator) < 1e-12:
            continue
        u, singular, vh = torch.linalg.svd(x.T @ y)
        correction = torch.ones(3, dtype=x.dtype, device=x.device)
        correction[-1] = torch.sign(torch.det(u @ vh))
        rotation = u @ torch.diag(correction) @ vh
        scale = (singular * correction).sum() / denominator
        aligned = scale * x @ rotation + ymean
        errors = torch.linalg.vector_norm(aligned - target[frame, keep].double(), dim=-1)
        total += float(errors.sum()) * 1000.; points += len(errors)
    return (total / points if points else None), points


def evaluate_prediction(pred, labels, obs, hidden=None, visible=None):
    """Return flat metric values plus counts/units, without updating parameters.

    PVE here means the declared sparse topology surface error. Joint-region
    masks require every regressor-support vertex to belong to that region.
    Empty valid sets return None and count=0, never a misleading zero error.
    """
    obs.validate(); labels.validate()
    if pred.mesh_world.shape != labels.mesh_world.shape:
        raise ValueError("Prediction and label topology/time dimensions differ")
    t, n, _ = labels.mesh_world.shape
    hidden = torch.zeros((t, n), dtype=torch.bool, device=labels.mesh_world.device) if hidden is None else hidden
    visible = obs.reliable_visible if visible is None else visible
    for mask in (hidden, visible):
        if mask.shape != (t, n) or mask.dtype != torch.bool:
            raise ValueError("Evaluation region masks must be bool [T,N]")
    if bool((hidden & visible).any()):
        raise ValueError("Hidden and visible evaluation regions must be disjoint")
    valid = labels.label_valid & obs.frame_valid[:, None]
    values, counts, units = {}, {}, {}
    def put(name, pair, unit="mm"):
        values[name], counts[name] = pair; units[name] = unit
    put("world_pve_mm", _mean_error(pred.mesh_world, labels.mesh_world, valid))
    put("hidden_pve_mm", _mean_error(pred.mesh_world, labels.mesh_world, valid & hidden))
    put("visible_pve_mm", _mean_error(pred.mesh_world, labels.mesh_world, valid & visible))
    put("pa_pve_mm", _pa_error(pred.mesh_world, labels.mesh_world, valid))
    weights = obs.root_weights
    root_gt = labels.root_world
    root_valid = labels.root_valid
    if root_gt is None:
        root_gt = torch.einsum("n,tnc->tc", weights, torch.where(valid[..., None], labels.mesh_world,
                                                             torch.zeros_like(labels.mesh_world)))
        root_valid = _supported_mask(valid, weights[None, :])[:, 0]
    root_valid = root_valid & obs.frame_valid
    put("root_error_mm", _mean_error(pred.root_world, root_gt, root_valid))
    centered_gt = labels.mesh_world - root_gt[:, None, :]
    centered_valid = valid & root_valid[:, None]
    put("centered_pve_mm", _mean_error(pred.centered_mesh, centered_gt, centered_valid))
    put("hidden_centered_pve_mm", _mean_error(pred.centered_mesh, centered_gt, centered_valid & hidden))
    put("visible_centered_pve_mm", _mean_error(pred.centered_mesh, centered_gt, centered_valid & visible))
    if t > 1:
        dt = obs.timestamps[1:] - obs.timestamps[:-1]
        pairs = (root_valid[:-1] & root_valid[1:]
                 & ((obs.frame_ids[1:] - obs.frame_ids[:-1]) == 1)
                 & torch.isfinite(dt) & (dt > 0))
        gt_step = root_gt[1:] - root_gt[:-1]
        put("root_step_error_mm", _mean_error(pred.root_step[1:], gt_step, pairs))
    else:
        put("root_step_error_mm", (None, 0))
    mesh_velocity, mesh_acceleration = _temporal_errors(pred.mesh_world, labels.mesh_world, valid, obs)
    root_velocity, root_acceleration = _temporal_errors(pred.root_world, root_gt, root_valid, obs)
    put("mesh_velocity_error_mm_s", mesh_velocity, "mm/s")
    put("mesh_acceleration_error_mm_s2", mesh_acceleration, "mm/s^2")
    put("root_velocity_error_mm_s", root_velocity, "mm/s")
    put("root_acceleration_error_mm_s2", root_acceleration, "mm/s^2")
    joint_gt, joint_valid = labels.joints_world, labels.joint_valid
    joint_pred = pred.joints_world
    regressor = obs.joint_regressor
    if joint_gt is None and regressor is not None:
        joint_gt = torch.einsum("jn,tnc->tjc", regressor,
                               torch.where(valid[..., None], labels.mesh_world, torch.zeros_like(labels.mesh_world)))
        joint_valid = _supported_mask(valid, regressor)
    if joint_pred is None and regressor is not None:
        joint_pred = torch.einsum("jn,tnc->tjc", regressor,
                                  torch.where(valid[..., None], pred.mesh_world, torch.zeros_like(pred.mesh_world)))
    if joint_gt is not None and joint_pred is not None:
        joint_valid = joint_valid & obs.frame_valid[:, None]
        put("world_mpjpe_mm", _mean_error(joint_pred, joint_gt, joint_valid))
        put("centered_mpjpe_mm", _mean_error(joint_pred - pred.root_world[:, None],
                                           joint_gt - root_gt[:, None],
                                           joint_valid & root_valid[:, None]))
        put("pa_mpjpe_mm", _pa_error(joint_pred, joint_gt, joint_valid))
        if regressor is not None:
            put("hidden_mpjpe_mm", _mean_error(joint_pred, joint_gt,
                                               joint_valid & _supported_mask(hidden, regressor)))
            put("visible_mpjpe_mm", _mean_error(joint_pred, joint_gt,
                                                joint_valid & _supported_mask(visible, regressor)))
        joint_velocity, joint_acceleration = _temporal_errors(joint_pred, joint_gt, joint_valid, obs)
        put("joint_velocity_error_mm_s", joint_velocity, "mm/s")
        put("joint_acceleration_error_mm_s2", joint_acceleration, "mm/s^2")
    values.update({
        "metric_counts": counts, "metric_units": units,
        "alignment": {"global": "none", "centered": "declared root removed",
                      "pa": "per-frame similarity, proper rotation, additional metric"},
        "topology": (obs.metadata or {}).get("topology", "declared_observation_topology"),
        "joint_region_rule": "all fixed-regressor support vertices inside the region",
        "valid_frames": int(obs.frame_valid.sum().item()),
    })
    return values
