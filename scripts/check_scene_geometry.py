"""CPU checks of scene metadata and coordinate algebra; no RGB alignment claim."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motionttt.paths import ProjectPaths
from motionttt.data.scene_geometry import (
    body_motion_reference, body_motion_to_scene_world, camera_from_scene_world,
    project_scene_points, source_motion_indices, transform_scene_points,
)

UPSTREAM = {
    "training_code": {
        "repository": "https://github.com/pixelite1201/BEDLAM",
        "commit": "f1828fd7b13c352020ba3e908da192564eee07e5",
        "file": "data_processing/df_full_body.py",
        "functions": ["unreal2cv2", "get_cam_rotmat", "get_global_orient", "get_params"],
    },
    "render_code": {
        "repository": "https://github.com/PerceivingSystems/bedlam_render",
        "commit": "82d6c67a0f33d73f0cc73d28b3c063824047718c",
        "files": ["unreal/render/unreal_coordinate_system.md",
                  "unreal/render/Core/Python/create_level_sequences_csv.py"],
        "functions": ["add_level_sequence"],
    },
}


def official_expression(mesh, body, location_cm, angles_deg):
    """Independent expanded reference equations with OpenCV Rodrigues rotations.

    This evaluates the final mesh expression of the cited official functions;
    it does not import their model-dependent module or claim RGB ground truth.
    """
    yaw, pitch, roll = [float(x) for x in angles_deg]
    body_yaw = float(body["Yaw"])
    def rotation(axis_angle):
        return cv2.Rodrigues(np.deg2rad(np.asarray(axis_angle, dtype=np.float64)))[0]
    pitch_roll = rotation([0., 0., -roll]) @ rotation([-pitch, 0., 0.])
    body_camera_yaw = rotation([0., body_yaw - 90. - yaw, 0.])
    camera_yaw = rotation([0., -yaw, 0.])
    converted_motion = mesh * [1., -1., -1.]
    body_cm = np.array([float(body[k]) for k in ("X", "Y", "Z")])
    relative = np.roll((body_cm - location_cm) / 100., 2) * [1., -1., 1.]
    return ((pitch_roll @ body_camera_yaw @ converted_motion.T).T
            + pitch_roll @ camera_yaw @ relative)


def indexing_failure_checks():
    cases = [
        ([0, 1], 2, 3, IndexError),  # Index 3 equals length and is invalid.
        ([-1, 0], 0, 3, ValueError),
        ([0, 0], 0, 3, ValueError),
        ([0., 1.], 0, 3, ValueError),
        ([0, 1], -1, 3, ValueError),
    ]
    for frame_ids, offset, length, exception in cases:
        try:
            source_motion_indices(np.asarray(frame_ids), offset, length)
        except exception:
            continue
        raise AssertionError("Invalid animation index was accepted")
    np.testing.assert_array_equal(source_motion_indices(np.arange(3), 2, 5), [2, 3, 4])
    return len(cases)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths")
    parser.add_argument("--motion-root", type=Path)
    args = parser.parse_args()
    paths = ProjectPaths.load(args.paths)
    manifest = paths.dataset("BEDLAM/manifests/sequences.jsonl")
    sequences = [json.loads(line) for line in manifest.read_text().splitlines() if line]
    rng = np.random.default_rng(20261003)
    records = []
    all_motion_paths = set()
    max_error = max_orthogonality = max_inverse_error = max_det_error = 0.
    synthetic_points = rng.normal(size=(37, 3))
    negative_cases = indexing_failure_checks()
    motion_arrays_checked = 0
    for record in sequences:
        scene = json.loads(Path(record["scene"]).read_text())
        with np.load(record["camera"], allow_pickle=False) as arrays:
            frame_ids = arrays["frame_ids"]
            locations = arrays["camera_location_unreal_cm"]
            angles = arrays["camera_yaw_pitch_roll_deg"]
            intrinsics = arrays["K"]
            timestamps = arrays["timestamps"]
        count = int(scene["declared_frames"])
        assert count == int(record["frames"]) == len(frame_ids)
        assert np.array_equal(frame_ids, np.arange(count))
        assert np.allclose(timestamps, frame_ids / 30., atol=1e-12)
        transforms = camera_from_scene_world(locations, angles)
        rotation = transforms[:, :3, :3]
        max_orthogonality = max(max_orthogonality, float(np.abs(
            np.swapaxes(rotation, -1, -2) @ rotation - np.eye(3)).max()))
        max_det_error = max(max_det_error, float(np.abs(np.linalg.det(rotation) - 1.).max()))
        identity = transforms @ np.linalg.inv(transforms)
        max_inverse_error = max(max_inverse_error, float(np.abs(identity - np.eye(4)).max()))
        for body in scene["bodies"]:
            reference = body_motion_reference(body)
            required_frames = reference.start_frame + count
            # This checks metadata index semantics with a minimal synthetic length.
            # Actual animation coverage is checked only if --motion-root is supplied.
            source_motion_indices(frame_ids, reference.start_frame, required_frames)
            relative_path = str(reference.relative_path)
            all_motion_paths.add(relative_path)
            motion_coverage = False
            if args.motion_root:
                motion_path = args.motion_root / reference.relative_path
                if motion_path.exists():
                    with np.load(motion_path, allow_pickle=False) as motion:
                        poses, trans = motion["poses"], motion["trans"]
                        assert poses.ndim == 2 and poses.shape[1] == 165
                        assert trans.shape == (len(poses), 3)
                        assert np.isfinite(poses).all() and np.isfinite(trans).all()
                        source_motion_indices(frame_ids, reference.start_frame, len(poses))
                    motion_arrays_checked += 1
                    motion_coverage = True
            world_points = body_motion_to_scene_world(synthetic_points, body)
            for frame in sorted(set([0, count // 2, count - 1])):
                actual = transform_scene_points(world_points, transforms[frame])
                expected = official_expression(synthetic_points, body, locations[frame], angles[frame])
                error = float(np.abs(actual - expected).max())
                max_error = max(max_error, error)
                assert error < 1e-10
                pixels, depth, valid = project_scene_points(world_points, transforms[frame], intrinsics[frame])
                assert np.isfinite(pixels[valid]).all() and np.isfinite(depth).all()
            records.append({
                "sequence": record["sequence"],
                "body": body["Body"],
                "motion_relative_path": relative_path,
                "start_frame": reference.start_frame,
                "video_frames": count,
                "required_minimum_motion_frames": required_frames,
                "actual_motion_coverage_checked": motion_coverage,
            })
    assert max_orthogonality < 1e-12 and max_det_error < 1e-12 and max_inverse_error < 1e-12
    report = {
        "protocol": "bedlam_scene_metadata_and_synthetic_geometry_algebra",
        "device": "cpu",
        "upstream": UPSTREAM,
        "scene_count": len(sequences),
        "person_instances": len(records),
        "distinct_motion_paths": len(all_motion_paths),
        "video_frames_checked": sum(int(x["frames"]) for x in sequences),
        "animation_start_frame_min": min(x["start_frame"] for x in records),
        "animation_start_frame_max": max(x["start_frame"] for x in records),
        "metadata_frame_index_checks_passed": True,
        "negative_index_cases_rejected": negative_cases,
        "synthetic_geometry_reference_checks": len(records) * 3,
        "canonical_vs_official_expression_max_error_m": max_error,
        "camera_rotation_orthogonality_max_error": max_orthogonality,
        "camera_rotation_determinant_max_error": max_det_error,
        "camera_transform_inverse_max_error": max_inverse_error,
        "motion_arrays_checked": motion_arrays_checked,
        "all_motion_coverage_checked": motion_arrays_checked == len(records),
        "body_model_geometry_checked": False,
        "rgb_to_body_projection_verified": False,
        "occlusion_visibility_verified": False,
        "training_ready": False,
        "records": records,
    }
    output = paths.asset("diagnostics/scene_geometry_checks.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("records", "upstream")}, indent=2))


if __name__ == "__main__":
    main()
