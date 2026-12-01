"""Prepare label-free DuoMo conditions from a single-person RGB clip and calibration."""

import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from motionttt.storage import atomic_output
from motionttt.ttt.episodic import AdaptationFailure
from .api import Backend
from .frontend import RGBFrontend
from .masks import limb_raster, missing_limb_and_duration, points_in_raster


def _read_frames(spec, base):
    if ("video" in spec) == ("frames" in spec):
        raise ValueError("Supply exactly one of video or frames")
    if "video" in spec:
        cap = cv2.VideoCapture(str(base / spec["video"]))
        if not cap.isOpened():
            raise ValueError(f"Cannot open {spec['video']}")
        frames = []
        try:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
    else:
        frames = []
        for name in spec["frames"]:
            image = cv2.imread(str(base / name))
            if image is None:
                raise FileNotFoundError(base / name)
            frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if len(frames) < 2:
        raise ValueError("DuoMo requires at least two frames")
    return np.stack(frames)


def _read_camera(path, rgb):
    count, height, width = rgb.shape[:3]
    with np.load(path, allow_pickle=False) as data:
        frame_ids = np.array(data["frame_ids"])
        timestamps = np.array(data["timestamps"], dtype=np.float64)
        K = np.array(data["K"], dtype=np.float32)
        extrinsics = np.array(data["T_camera_from_world"], dtype=np.float32)
        valid = np.array(data.get("frame_valid", np.ones(count, dtype=bool)))
        size = np.tile([width, height], (count, 1))
        if "image_size" in data and not np.array_equal(data["image_size"], size):
            raise ValueError("Calibration and decoded RGB sizes differ")
    if (
        frame_ids.shape != (count,)
        or frame_ids.dtype.kind not in "iu"
        or not (np.diff(frame_ids.astype(np.int64)) > 0).all()
        or timestamps.shape != (count,)
        or not np.isfinite(timestamps).all()
        or not (np.diff(timestamps) > 0).all()
        or valid.shape != (count,)
        or valid.dtype != bool
    ):
        raise ValueError("Frame IDs, timestamps and frame_valid must align with the decoded frames")
    if (
        K.shape != (count, 3, 3)
        or not np.isfinite(K).all()
        or (K[:, (0, 1), (0, 1)] <= 0).any()
        or not np.allclose(K[:, 2], [0, 0, 1])
    ):
        raise ValueError("Supply one valid camera intrinsic matrix per frame")
    if (
        extrinsics.shape != (count, 4, 4)
        or not np.isfinite(extrinsics).all()
        or not np.allclose(extrinsics[:, 3], [0, 0, 0, 1], atol=1e-5)
        or not np.allclose(extrinsics[0], np.eye(4), atol=1e-4)
    ):
        raise ValueError(
            "Use homogeneous camera-from-world transforms in the first camera's coordinate system"
        )
    rotations = extrinsics[:, :3, :3]
    if not np.allclose(
        rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-4
    ) or not np.allclose(np.linalg.det(rotations), 1, atol=1e-4):
        raise ValueError("Camera rotations must be orthonormal")
    return dict(
        K=torch.from_numpy(K),
        T_camera_from_world=torch.from_numpy(extrinsics),
        frame_ids=torch.from_numpy(frame_ids.astype(np.int64)),
        timestamps=torch.from_numpy(timestamps),
        frame_valid=torch.from_numpy(valid),
        image_size=torch.from_numpy(size),
    )


def _extract(frontend, rgb, camera, allowed, mask, seed):
    pixels = rgb.copy()
    pixels[mask] = 0
    pixels = torch.from_numpy(pixels)
    calibration = {key: camera[key] for key in ("K", "image_size", "frame_ids", "frame_valid")}
    calibration.update(allowed_mask=allowed, seed=seed)
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.manual_seed(seed)
            result = frontend(pixels, calibration)
    except ValueError as exc:
        if str(exc) in {
            "No permitted real RGB frame is available for extraction",
            "No permitted person was detected; dense correspondences cannot be fabricated",
        }:
            raise AdaptationFailure(str(exc)) from exc
        raise
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
    finite = torch.isfinite(result.uv).all(-1) & torch.isfinite(result.confidence)
    visible = allowed & finite & result.reliable_visible & ~points_in_raster(result.uv, mask, margin=2)
    feature_permission = allowed.any(-1) & camera["frame_valid"] & pixels.flatten(1).any(-1).bool()
    return SimpleNamespace(
        **camera,
        uv=torch.where(visible[..., None], result.uv, 0),
        confidence=torch.where(visible, result.confidence, 0),
        visible=visible,
        features=torch.where(feature_permission[:, None], result.features, 0),
    )


def _batch(obs, allowed, device):
    valid = allowed & (obs.confidence > 0) & obs.frame_valid[:, None]
    if int(valid.sum()) < 4:
        raise AdaptationFailure("Insufficient fresh dense observations")
    raw = 100 * obs.confidence / (1 - obs.confidence).clamp_min(torch.finfo(torch.float32).eps)
    points = torch.where(valid[..., None], torch.cat((obs.uv, raw[..., None]), -1), 0)
    length = len(obs.frame_ids)
    batch = {
        "lo6d_mesh2d": points[None],
        "imgfeat": obs.features.reshape(length, -1, 1024)[None],
        "cam_k": obs.K[None],
        "cam_motion": torch.linalg.inv(obs.T_camera_from_world)[None, :, :3, :],
        "valid_frame": valid.any(-1)[None].float(),
        "body_height": torch.tensor([-1.0]),
    }
    return {key: value.to(device) for key, value in batch.items()}


def _topology(upstream):
    assets = upstream / "src/assets"
    groups = json.loads((assets / "lod6_part.json").read_text())
    parts = torch.full((595,), -1, dtype=torch.long)
    for idx, name in enumerate(
        ("head", "torso", "upper_left", "upper_right", "lower_left", "lower_right")
    ):
        parts[groups[name]] = idx
    if (parts < 0).any():
        raise ValueError("Incomplete DuoMo body-part topology")
    regressor = torch.load(
        assets / "lod6_to_joints.pt", map_location="cpu", weights_only=True
    ).to_dense()
    weights = regressor[12].float()
    return parts, weights / weights.sum()


def prepare(config: dict, input_path: Path, output: Path, supports: int, device: str):
    """Build a movable case.pt. Independent camera calibration is required."""
    if supports < 0:
        raise ValueError("Support count must be nonnegative")
    input_path = Path(input_path)
    spec = json.loads(input_path.read_text())
    seed = int(spec.get("seed", 0))
    draw = int(spec.get("support_seed", 11))
    rgb = _read_frames(spec, input_path.parent)
    camera = _read_camera(input_path.parent / spec["camera"], rgb)
    if "deployment_mask" in spec:
        mask = np.load(input_path.parent / spec["deployment_mask"], allow_pickle=False)
        if mask.shape != rgb.shape[:3] or mask.dtype != bool:
            raise ValueError("deployment_mask must be a boolean [T,H,W] .npy")
    else:
        mask = np.zeros(rgb.shape[:3], dtype=bool)
    output = Path(output)
    target = output if output.suffix == ".pt" else output / "case.pt"
    if target.exists():
        raise FileExistsError(target)
    parts, root_weights = _topology(Path(config["paths"]["upstream_root"]))
    backend = Backend(config, device)
    try:
        with tempfile.TemporaryDirectory(prefix="motionttt-duomo-") as temp:
            frontend = RGBFrontend(config["paths"], temp)
            permitted = camera["frame_valid"][:, None].expand(-1, 595)
            deployed = _extract(frontend, rgb, camera, permitted, mask, seed + 10)
            observed = deployed.visible & (deployed.confidence > 0)

            def branch(allowed, raster, branch_seed):
                fresh = _extract(frontend, rgb, camera, allowed, raster, branch_seed + 10)
                return backend.prepare_branch(
                    _batch(fresh, allowed, backend.device), root_weights, branch_seed
                )

            final = branch(observed, mask, seed + 3000)
            region, durations, _ = missing_limb_and_duration(deployed, observed, parts)
            support_views, reason = [], None
            try:
                for i in range(supports):
                    extra, erased, _ = limb_raster(
                        deployed,
                        observed,
                        parts,
                        [region],
                        durations[i % 2],
                        seed + draw + 100 + i * 997,
                    )
                    anchors = observed & ~erased
                    support_views.append(
                        {
                            "anchors": anchors,
                            "target_mask": erased,
                            "cache": branch(anchors, mask | extra, seed + 1000 + i),
                        }
                    )
            except AdaptationFailure as exc:
                # The same valid frozen deployment prediction is still available.
                support_views.clear()
                reason = str(exc)
            targets = {
                name: getattr(deployed, name)
                for name in (
                    "frame_ids",
                    "K",
                    "T_camera_from_world",
                    "frame_valid",
                    "image_size",
                    "uv",
                    "confidence",
                )
            }
            data = {
                "format": "motionttt.duomo.case.v1",
                "contains_labels": False,
                "targets": targets,
                "supports": support_views,
                "final": final,
                "fallback_reason": reason,
            }
            with atomic_output(target) as out:
                torch.save(data, out)
    finally:
        backend.close()
    return {
        "case": str(target),
        "frames": len(rgb),
        "supports": len(support_views),
        "fallback_reason": reason,
    }
