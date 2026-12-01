"""Construct a time-localized mask on a limb using permitted RGB observations."""

import math

import cv2
import numpy as np
import torch


def missing_limb_and_duration(observations, visible, parts):
    choices = []
    for part_id in (2, 3, 4, 5):
        points = parts == part_id
        if not points.any():
            continue
        fraction = visible[:, points].float().mean(-1)
        choices.append((float((1 - fraction)[observations.frame_valid].mean()), part_id, fraction))
    if not choices:
        raise ValueError("No declared limb topology")
    # Tie break on part ID, never on GT/body reconstruction errors.
    _, part_id, fraction = max(choices, key=lambda x: (x[0], -x[1]))
    dt = float(torch.median(observations.timestamps[1:] - observations.timestamps[:-1]))
    missing = ((fraction < 0.5) & observations.frame_valid).cpu().tolist()
    runs = []
    current = 0
    for absent in missing + [False]:
        if absent:
            current += 1
        elif current:
            runs.append(current * dt)
            current = 0
    duration = float(torch.tensor(runs).median()) if runs else 1.0
    durations = [max(0.25, min(2.0, duration / 2)), max(0.25, min(2.0, duration))]
    return (
        part_id,
        durations,
        {
            "selected_part_id": part_id,
            "missing_run_seconds": runs,
            "duration_seconds": duration,
            "selection_inputs": "permitted visibility and timestamps only",
        },
    )


def points_in_raster(uv, mask, margin=0):
    """Integer pixel lookup, excluding out-of-frame points; optional image dilation."""
    mask = np.asarray(mask, dtype=np.bool_)
    if mask.ndim != 3 or len(mask) != len(uv):
        raise ValueError("Raster must have shape [T,H,W]")
    if int(margin) != margin or margin < 0:
        raise ValueError("Margin must be a nonnegative integer")
    margin = int(margin)
    if margin:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
        mask = np.stack([cv2.dilate(x.astype(np.uint8), kernel) > 0 for x in mask])
    q = uv.detach().cpu().numpy()
    T, H, W = mask.shape
    finite = np.isfinite(q).all(-1)
    xy = np.floor(np.nan_to_num(q, nan=-1, posinf=-1, neginf=-1)).astype(np.int64)
    valid = finite & (xy[..., 0] >= 0) & (xy[..., 0] < W) & (xy[..., 1] >= 0) & (xy[..., 1] < H)
    hit = (
        mask[np.arange(T)[:, None], np.clip(xy[..., 1], 0, H - 1), np.clip(xy[..., 0], 0, W - 1)] & valid
    )
    return torch.as_tensor(hit, device=uv.device)


def limb_raster(obs, available, parts, part_ids, seconds, seed, padding=4):
    """Three PCA-binned capsules following reliable 2D estimates of one limb.

    A torso mask can be used only as an independent check. No hidden 2D values
    participate: callers must supply deployed observations and permissions for S.
    """
    from motionttt.ttt.episodic import AdaptationFailure

    uv = obs.uv.detach().cpu().numpy()
    avail = available.detach().cpu().numpy()
    ids = np.isin(parts.detach().cpu().numpy(), part_ids)
    T, N = avail.shape
    W, H = map(int, obs.image_size[0].tolist())
    dt = float((obs.timestamps[1:] - obs.timestamps[:-1]).median())
    n = round(seconds / dt)
    starts = torch.randperm(max(1, T - n + 1), generator=torch.Generator().manual_seed(seed)).tolist()
    for first in starts:
        if first + n > T or not bool(obs.frame_valid[first : first + n].all()):
            continue
        mask = np.zeros((T, H, W), dtype=bool)
        covered = 0
        for t in range(first, first + n):
            q = uv[t, avail[t] & ids & (obs.confidence[t].detach().cpu().numpy() > 0)]
            q = q[np.isfinite(q).all(-1)]
            if len(q) < 4:
                continue
            center = q.mean(0)
            _, axes = np.linalg.eigh(np.cov((q - center).T))
            axis = axes[:, -1]
            normal = np.array([-axis[1], axis[0]])
            along = (q - center) @ axis
            edges = np.quantile(along, [0, 1 / 3, 2 / 3, 1])
            nodes = []
            radii = []
            for i in range(3):
                local = q[(along >= edges[i]) & (along <= edges[i + 1])]
                if not len(local):
                    continue
                node = np.median(local, axis=0)
                radius = float(np.quantile(np.abs((local - node) @ normal), 0.95)) + padding
                nodes.append(np.rint(node).astype(int))
                radii.append(max(padding, math.ceil(radius)))
            canvas = np.zeros((H, W), np.uint8)
            for node, radius in zip(nodes, radii):
                cv2.circle(canvas, tuple(node), radius, 1, -1)
            for i in range(len(nodes) - 1):
                cv2.line(canvas, tuple(nodes[i]), tuple(nodes[i + 1]), 1, 2 * max(radii[i : i + 2]))
            mask[t] = canvas.astype(bool)
            covered += 1
        if covered < 0.8 * n:
            continue
        M = available & points_in_raster(obs.uv, mask)
        if int(M.sum()) < 32 or int((available & ~M).sum()) < 4:
            continue
        return (
            mask,
            M,
            {
                "first_frame": first,
                "stop_frame": first + n,
                "requested_seconds": seconds,
                "raster_frames": covered,
                "target_part_ids": list(part_ids),
                "available_target_points": int(M.sum()),
            },
        )
    raise AdaptationFailure(
        "No reliable single-limb interval for " + str(part_ids) + " at " + str(seconds) + " seconds"
    )
