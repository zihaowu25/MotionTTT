"""Strict resources for licensed, gender-matched BEDLAM SMPL-X references."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from motionttt.data.scene_geometry import source_motion_indices


class MissingBodyResources(RuntimeError):
    """A required licensed model or animation is absent."""


@dataclass(frozen=True)
class BodyModelSpec:
    gender: str
    path: Path
    vertices: int
    stored_shape_expression_components: int
    shape_capacity: int


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_gendered_models(model_root):
    root = Path(model_root).resolve()
    models = {}
    missing = []
    for gender in ("male", "female"):
        filename = "SMPLX_" + gender.upper() + ".npz"
        candidates = [root / filename, root / "smplx" / filename,
                      root / "models" / "smplx" / filename]
        found = [p for p in candidates if p.is_file()]
        if not found:
            missing.append(filename)
            continue
        # All candidate folders are beneath the explicitly supplied official root.
        models[gender] = found[0]
    if missing:
        raise MissingBodyResources("Missing SMPL-X v1.1 gendered models: " + ", ".join(missing))
    return models


def inspect_model(gender, path):
    if gender not in ("male", "female"):
        raise ValueError("Gendered references require male or female models")
    if Path(path).name != "SMPLX_" + gender.upper() + ".npz":
        raise ValueError("Model filename does not match animation gender")
    with np.load(path, allow_pickle=False) as arrays:
        template = arrays["v_template"]
        shape_directions = arrays["shapedirs"]
        if template.shape != (10475, 3) or not np.isfinite(template).all():
            raise ValueError("Expected a full 10475-vertex SMPL-X template")
        if shape_directions.ndim != 3 or shape_directions.shape[:2] != (10475, 3):
            raise ValueError("Invalid SMPL-X shape directions")
        components = shape_directions.shape[-1]
        # smplx==0.1.28 uses 300 shape + 100 expression components in a full
        # SMPL-X archive, and its reduced archive uses 10 shape + 10 expression.
        if components >= 400:
            capacity = 300
        elif components == 20:
            capacity = 10
        else:
            raise ValueError("Unsupported shape/expression layout; no capacity is assumed")
    return BodyModelSpec(gender, Path(path), 10475, components, capacity)


def load_animation_frames(path, frame_ids, start_frame):
    path = Path(path)
    if not path.is_file():
        raise MissingBodyResources("Missing animation: " + str(path))
    with np.load(path, allow_pickle=False) as arrays:
        poses = np.asarray(arrays["poses"])
        trans = np.asarray(arrays["trans"])
        betas = np.asarray(arrays["betas"])
        gender = str(arrays["gender"].item()).lower()
        if gender not in ("male", "female"):
            raise ValueError("Expected official gendered animation, not a neutral substitute")
        if poses.ndim != 2 or poses.shape[1] != 165:
            raise ValueError("Expected poses with shape [N,165]")
        if trans.shape != (len(poses), 3):
            raise ValueError("poses and trans lengths must match")
        if betas.ndim != 1 or not len(betas):
            raise ValueError("Expected one-dimensional nonempty betas")
        if not all(np.isfinite(x).all() for x in (poses, trans, betas)):
            raise ValueError("Nonfinite motion parameters")
        fps = float(arrays["mocap_frame_rate"].item())
        if not np.isclose(fps, 30., rtol=0., atol=1e-8):
            raise ValueError("This pilot requires 30fps animations without resampling")
        indices = source_motion_indices(np.asarray(frame_ids), start_frame, len(poses))
        return {
            "poses": np.asarray(poses[indices], dtype=np.float32),
            "trans": np.asarray(trans[indices], dtype=np.float32),
            "betas": np.asarray(betas, dtype=np.float32),
            "gender": gender,
            "source_frame_ids": indices,
            "mocap_frame_rate": fps,
            "source_motion_frames": len(poses),
        }


def build_model(spec, num_betas, batch_size, device):
    import smplx
    import torch
    if num_betas > spec.shape_capacity:
        raise ValueError("Animation betas exceed the explicitly inspected model capacity")
    model = smplx.SMPLX(
        str(spec.path), gender=spec.gender, ext="npz", num_betas=num_betas,
        use_pca=False, flat_hand_mean=True, batch_size=batch_size,
        dtype=torch.float32,
    ).to(device)
    if model.num_betas != num_betas or model.shapedirs.shape[-1] != num_betas:
        raise ValueError("SMPL-X silently changed the requested beta dimension")
    model.eval()
    return model


def generate_animation_geometry(model, animation, device):
    import torch
    poses = torch.as_tensor(animation["poses"], device=device)
    trans = torch.as_tensor(animation["trans"], device=device)
    betas = torch.as_tensor(animation["betas"], device=device)
    betas = betas.unsqueeze(0).expand(len(poses), -1)
    with torch.no_grad():
        result = model(
            betas=betas, global_orient=poses[:, :3], body_pose=poses[:, 3:66],
            jaw_pose=poses[:, 66:69], leye_pose=poses[:, 69:72],
            reye_pose=poses[:, 72:75], left_hand_pose=poses[:, 75:120],
            right_hand_pose=poses[:, 120:165], transl=trans,
        )
    vertices = result.vertices.detach().cpu().numpy()
    joints = result.joints.detach().cpu().numpy()
    if vertices.shape != (len(poses), 10475, 3):
        raise ValueError("Unexpected generated mesh shape")
    if not np.isfinite(vertices).all() or not np.isfinite(joints).all():
        raise ValueError("Generated body geometry is nonfinite")
    return vertices, joints
