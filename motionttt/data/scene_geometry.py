"""BEDLAM scene coordinates and explicit animation indexing.

Scene world coordinates are (Unreal Y, -Unreal Z, Unreal X), in metres.
This module transforms geometry, not image-derived observations or test labels.
"""
from dataclasses import dataclass
from pathlib import PurePosixPath
import re

import numpy as np

UNREAL_TO_SCENE = np.array([[0., 1., 0.], [0., 0., -1.], [1., 0., 0.]])
SMPL_TO_CV = np.diag([1., -1., -1.])


def parse_scene_comment(comment):
    fields = {}
    for item in str(comment).split(";"):
        if not item:
            continue
        name, separator, value = item.partition("=")
        if not separator or not name or name in fields:
            raise ValueError("Malformed or duplicate scene comment field")
        fields[name] = value
    return fields


@dataclass(frozen=True)
class BodyMotionReference:
    subject: str
    motion_id: str
    start_frame: int

    @property
    def relative_path(self):
        return PurePosixPath(self.subject, self.motion_id, "motion_seq.npz")


def body_motion_reference(body_row):
    identifier = str(body_row["Body"])
    if not re.fullmatch(r"[A-Za-z0-9_]+_[0-9]+", identifier):
        raise ValueError("Expected a subject and numeric animation identifier")
    subject, motion_id = identifier.rsplit("_", 1)
    fields = parse_scene_comment(body_row["Comment"])
    value = fields.get("start_frame")
    if value is None or not re.fullmatch(r"[0-9]+", value):
        raise ValueError("start_frame must be a nonnegative animation offset")
    return BodyMotionReference(subject, motion_id, int(value))


def source_motion_indices(frame_ids, start_frame, num_motion_frames):
    """Video frame i reads animation frame i + start_frame, without resampling."""
    frame_ids = np.asarray(frame_ids)
    if frame_ids.ndim != 1 or not np.issubdtype(frame_ids.dtype, np.integer):
        raise ValueError("frame_ids must be a one-dimensional integer array")
    if (isinstance(start_frame, (bool, np.bool_))
            or not isinstance(start_frame, (int, np.integer))
            or start_frame < 0):
        raise ValueError("start_frame must be a nonnegative integer")
    if (isinstance(num_motion_frames, (bool, np.bool_))
            or not isinstance(num_motion_frames, (int, np.integer))
            or num_motion_frames <= 0):
        raise ValueError("num_motion_frames must be positive")
    if np.any(frame_ids < 0) or np.any(np.diff(frame_ids) <= 0):
        raise ValueError("frame_ids must be nonnegative and strictly increasing")
    # Check before addition so unusually large integers cannot silently overflow.
    if len(frame_ids) and int(frame_ids[-1]) >= int(num_motion_frames) - int(start_frame):
        raise IndexError("Video frames exceed the available source animation")
    return frame_ids.astype(np.int64) + int(start_frame)


def _finite_xyz(values, name):
    values = np.asarray(values, dtype=np.float64)
    if values.shape[-1:] != (3,) or not np.all(np.isfinite(values)):
        raise ValueError(name + " must contain finite three-dimensional coordinates")
    return values


def _rotation(axis, angle_degrees):
    radians = np.deg2rad(np.asarray(angle_degrees, dtype=np.float64))
    if not np.all(np.isfinite(radians)):
        raise ValueError("Rotation angle must be finite")
    c, s = np.cos(radians), np.sin(radians)
    matrix = np.broadcast_to(np.eye(3), radians.shape + (3, 3)).copy()
    if axis == "x":
        matrix[..., 1, 1] = c; matrix[..., 1, 2] = -s
        matrix[..., 2, 1] = s; matrix[..., 2, 2] = c
    elif axis == "y":
        matrix[..., 0, 0] = c; matrix[..., 0, 2] = s
        matrix[..., 2, 0] = -s; matrix[..., 2, 2] = c
    elif axis == "z":
        matrix[..., 0, 0] = c; matrix[..., 0, 1] = -s
        matrix[..., 1, 0] = s; matrix[..., 1, 1] = c
    else:
        raise ValueError("Unknown rotation axis")
    return matrix


def unreal_locations_to_scene(locations_cm):
    return _finite_xyz(locations_cm, "Unreal locations") @ UNREAL_TO_SCENE.T / 100.


def camera_from_scene_world(location_unreal_cm, yaw_pitch_roll_deg):
    """Return scene-world-to-CV-camera matrices, using final camera CSV poses."""
    locations = unreal_locations_to_scene(location_unreal_cm)
    angles = _finite_xyz(yaw_pitch_roll_deg, "Camera angles")
    shape = np.broadcast_shapes(locations.shape[:-1], angles.shape[:-1])
    angles = np.broadcast_to(angles, shape + (3,))
    locations = np.broadcast_to(locations, shape + (3,))
    yaw, pitch, roll = [angles[..., i] for i in range(3)]
    rotation = _rotation("z", -roll) @ _rotation("x", -pitch) @ _rotation("y", -yaw)
    matrix = np.broadcast_to(np.eye(4), shape + (4, 4)).copy()
    matrix[..., :3, :3] = rotation
    matrix[..., :3, 3] = -(rotation @ locations[..., None])[..., 0]
    return matrix


def body_motion_to_scene_world(mesh_smpl, body_row):
    """Place already generated SMPL-X motion geometry into a fixed scene world.

    The input mesh includes the original motion translation in metres.
    Nonzero body pitch/roll are rejected because this pilot uses yaw-only placement.
    """
    mesh = _finite_xyz(mesh_smpl, "SMPL-X geometry")
    if abs(float(body_row["Pitch"])) > 1e-8 or abs(float(body_row["Roll"])) > 1e-8:
        raise ValueError("Body pitch/roll placement has not been validated")
    yaw = float(body_row["Yaw"])
    rotation = _rotation("y", yaw - 90.) @ SMPL_TO_CV
    translation = unreal_locations_to_scene([float(body_row[k]) for k in ("X", "Y", "Z")])
    return mesh @ rotation.T + translation


def transform_scene_points(points, camera_from_world):
    points = _finite_xyz(points, "Scene points")
    matrix = np.asarray(camera_from_world, dtype=np.float64)
    if matrix.shape[-2:] != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError("Expected finite world-to-camera 4x4 matrices")
    if not np.allclose(matrix[..., 3, :], [0., 0., 0., 1.]):
        raise ValueError("Invalid homogeneous transform")
    return points @ np.swapaxes(matrix[..., :3, :3], -1, -2) + matrix[..., None, :3, 3]


def project_scene_points(points, camera_from_world, intrinsics):
    """Return pixels, depth, and positive-depth validity without inventing labels."""
    camera_points = transform_scene_points(points, camera_from_world)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    if intrinsics.shape[-2:] != (3, 3) or not np.all(np.isfinite(intrinsics)):
        raise ValueError("Expected finite camera intrinsics")
    image = camera_points @ np.swapaxes(intrinsics, -1, -2)
    depth = camera_points[..., 2]
    valid = depth > 1e-8
    denominator = np.where(valid, depth, 1.)
    pixels = image[..., :2] / denominator[..., None]
    pixels = np.where(valid[..., None], pixels, np.nan)
    return pixels, depth, valid
