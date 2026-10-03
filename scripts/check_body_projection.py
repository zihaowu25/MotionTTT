"""Generate real BEDLAM GT-body projection previews, never backbone predictions."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motionttt.paths import ProjectPaths
from motionttt.data.body_projection import (
    MissingBodyResources, find_gendered_models, inspect_model, load_animation_frames,
    build_model, generate_animation_geometry, sha256_file,
)
from motionttt.data.scene_geometry import (
    body_motion_reference, body_motion_to_scene_world, camera_from_scene_world,
    project_scene_points,
)


def selected_video_frames(path, wanted_ids):
    wanted = set(int(x) for x in wanted_ids)
    frames, pts = {}, {}
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    index = 0
    try:
        while capture.isOpened() and index <= max(wanted):
            ok, image = capture.read()
            if not ok:
                break
            if index in wanted:
                frames[index] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                pts[index] = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.
            index += 1
    finally:
        capture.release()
    if set(frames) != wanted or not np.isclose(fps, 30.):
        raise ValueError("Could not decode the requested real 30fps video frames")
    for index in wanted:
        if abs(pts[index] - index / 30.) > 1e-4:
            raise ValueError("Video presentation time does not match requested frame")
    return frames, pts


def render_preview(path, video_frames, frame_ids, bodies, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, len(frame_ids), figsize=(5.4 * len(frame_ids), 3.5),
                                squeeze=False)
    colors = plt.get_cmap("tab20")
    for column, frame_id in enumerate(frame_ids):
        axis = axes[0, column]
        image = video_frames[int(frame_id)]
        axis.imshow(image)
        height, width = image.shape[:2]
        for body_number, data in enumerate(bodies):
            color = colors(body_number % 20)
            vertices = data["vertices_pixels"][column]
            validity = data["vertices_positive_depth"][column]
            sampled = np.arange(0, len(vertices), max(1, len(vertices) // 280))
            keep = validity[sampled]
            points = vertices[sampled][keep]
            axis.scatter(points[:, 0], points[:, 1], s=.3, color=[color], alpha=.13)
            joints = data["joints_pixels"][column, :22]
            valid = data["joints_positive_depth"][column, :22]
            for child in range(1, 22):
                parent = int(data["parents"][child])
                if parent < 0 or parent >= 22 or not (valid[child] and valid[parent]):
                    continue
                line = joints[[parent, child]]
                axis.plot(line[:, 0], line[:, 1], linewidth=.65, color=color)
            joint = joints[0]
            if valid[0] and 0 <= joint[0] < width and 0 <= joint[1] < height:
                axis.text(joint[0], joint[1], str(body_number), fontsize=5, color=color,
                          bbox={"facecolor": "black", "alpha": .3, "pad": .2})
        axis.set_xlim(0, width); axis.set_ylim(height, 0)
        axis.set_title("Frame " + str(frame_id) + " / " + format(frame_id / 30., ".2f") + "s", fontsize=9)
        axis.axis("off")
    figure.suptitle(title, fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def scene_record_and_frames(paths, args):
    manifest = paths.dataset("BEDLAM/manifests/sequences.jsonl")
    records = [json.loads(x) for x in manifest.read_text().splitlines() if x]
    match = [x for x in records if x["sequence"] == args.sequence]
    if len(match) != 1:
        raise ValueError("Expected exactly one matching scene")
    record = match[0]
    scene = json.loads(Path(record["scene"]).read_text())
    count = int(scene["declared_frames"])
    if args.frames is None:
        frame_ids = np.unique(np.linspace(0, count - 1, 4, dtype=np.int64))
    else:
        frame_ids = np.asarray(args.frames, dtype=np.int64)
    if len(frame_ids) < 2 or len(frame_ids) > 8 or np.any(np.diff(frame_ids) <= 0):
        raise ValueError("Choose 2 to 8 distinct, increasing video frame indices")
    if frame_ids[0] < 0 or frame_ids[-1] >= count:
        raise IndexError("Requested preview frame is outside the actual video")
    return record, scene, count, frame_ids


def render_motion_reference(path, video_frames, frame_ids, points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, len(frame_ids), figsize=(5.4 * len(frame_ids), 3.5),
                                squeeze=False)
    colors = plt.get_cmap("tab20")
    for column, frame_id in enumerate(frame_ids):
        axis = axes[0, column]
        image = video_frames[int(frame_id)]
        axis.imshow(image)
        height, width = image.shape[:2]
        for index, data in enumerate(points):
            pixels, valid = data["pixels"], data["valid"]
            color = colors(index % 20)
            # Sampled trajectory is an animation-origin diagnostic, not pelvis GT.
            trajectory = pixels[valid]
            if len(trajectory) > 1:
                axis.plot(trajectory[:, 0], trajectory[:, 1], color=color,
                          alpha=.45, linewidth=.65)
            point = pixels[column]
            if valid[column] and 0 <= point[0] < width and 0 <= point[1] < height:
                axis.scatter([point[0]], [point[1]], color=[color], s=18, marker="+")
                axis.text(point[0], point[1], str(index), color=color, fontsize=6,
                          bbox={"facecolor": "black", "alpha": .4, "pad": .3})
        axis.set_xlim(0, width); axis.set_ylim(height, 0)
        axis.set_title("Frame " + str(frame_id) + " / " + format(frame_id / 30., ".2f") + "s", fontsize=9)
        axis.axis("off")
    figure.suptitle("BEDLAM animation translation origins — no body model, not pelvis GT", fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def run_motion_reference(paths, args, report, output):
    if args.device != "cpu":
        raise ValueError("The reference-points diagnostic is CPU-only")
    record, scene, count, frame_ids = scene_record_and_frames(paths, args)
    with np.load(record["camera"], allow_pickle=False) as camera:
        transforms = camera_from_scene_world(camera["camera_location_unreal_cm"][frame_ids],
                                             camera["camera_yaw_pitch_roll_deg"][frame_ids])
        intrinsics = camera["K"][frame_ids]
        sizes = camera["image_size"][frame_ids]
    points, checks = [], []
    from motionttt.data.scene_geometry import source_motion_indices
    for body in scene["bodies"]:
        reference = body_motion_reference(body)
        motion_path = args.motion_root / reference.relative_path
        animation = load_animation_frames(motion_path, frame_ids, reference.start_frame)
        source_motion_indices(np.arange(count), reference.start_frame,
                              animation["source_motion_frames"])
        world = body_motion_to_scene_world(animation["trans"][:, None, :], body)
        pixels, depth, valid = project_scene_points(world, transforms, intrinsics)
        pixels, depth, valid = pixels[:, 0], depth[:, 0], valid[:, 0]
        inside = (valid & (pixels[:, 0] >= 0) & (pixels[:, 0] < sizes[:, 0])
                  & (pixels[:, 1] >= 0) & (pixels[:, 1] < sizes[:, 1]))
        checks.append({
            "body": body["Body"], "motion": str(motion_path),
            "motion_sha256": sha256_file(motion_path), "gender": animation["gender"],
            "source_frame_ids": animation["source_frame_ids"].tolist(),
            "source_motion_frames": animation["source_motion_frames"],
            "mocap_frame_rate": animation["mocap_frame_rate"],
            "reference_definition": "animation translation origin; not pelvis or body GT",
            "scene_points_m": world[:, 0].tolist(),
            "camera_depth_m": depth.tolist(),
            "pixels": [point.tolist() if ok else None for point, ok in zip(pixels, valid)],
            "positive_depth": valid.tolist(),
            "inside_image": inside.tolist(),
        })
        points.append({"pixels": pixels, "valid": valid})
    report.update({
        "protocol": "bedlam_motion_translation_origin_projection",
        "prediction_source": "official_animation_translation_only",
        "resources_ready": True,
        "body_instances": len(checks),
        "frame_ids": frame_ids.tolist(),
        "fps": 30.,
        "motion_full_scene_coverage_checked": True,
        "checks": checks,
        "body_model_geometry_checked": False,
        "body_model_used": False,
        "geometry_generated": False,
        "reference_points_generated": True,
        "RGB_GT_alignment_verified": False,
        "reference_definition": "animation translation origin; not pelvis or body GT",
        "depth_and_image_bounds_are_diagnostics_only": True,
    })
    if args.preflight_only:
        report["status"] = "motion_resources_ready_reference_preview_not_executed"
    else:
        video_frames, pts = selected_video_frames(record["video"], frame_ids)
        preview = paths.asset(args.preview_path or "previews/bedlam_motion_reference.png")
        preview.parent.mkdir(parents=True, exist_ok=True)
        render_motion_reference(preview, video_frames, frame_ids, points)
        report["status"] = "motion_reference_preview_generated"
        report["preview"] = str(preview)
        report["video_pts_seconds"] = {str(k): v for k, v in pts.items()}
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "checks"}, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths")
    parser.add_argument("--motion-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path,
                        help="Explicit official SMPL-X v1.1 gendered model folder")
    parser.add_argument("--model-version", choices=["1.1"])
    parser.add_argument("--sequence", default="seq_000000")
    parser.add_argument("--report-path", help="Relative path beneath assets; choose a new report to preserve history")
    parser.add_argument("--preview-path", help="Relative path beneath assets for the generated PNG")
    parser.add_argument("--frames", type=int, nargs="+",
                        help="Explicit original 30fps video frame indices")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--reference-points-only", action="store_true",
                        help="CPU animation-origin projection; no body model or pelvis GT")
    args = parser.parse_args()
    paths = ProjectPaths.load(args.paths)
    output = paths.asset(args.report_path or "diagnostics/body_projection_checks.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": "bedlam_gender_matched_smplx_ground_truth_projection",
        "prediction_source": "official_animation_and_gender_matched_body_model",
        "backbone_prediction": False,
        "sequence": args.sequence,
        "device_requested": args.device,
        "motion_root": str(args.motion_root.resolve()),
        "model_root": str(args.model_root.resolve()) if args.model_root else None,
        "model_version_declared": args.model_version,
        "model_version_independently_verified": False,
        "resources_ready": False,
        "geometry_generated": False,
        "body_model_geometry_checked": False,
        "RGB_GT_alignment_verified": False,
        "rgb_to_body_projection_verified": False,
        "visual_review_required": True,
        "occlusion_visibility_verified": False,
        "training_ready": False,
        "preview": None,
    }
    try:
        if args.reference_points_only:
            output = paths.asset(args.report_path or "diagnostics/motion_reference_checks.json")
            return run_motion_reference(paths, args, report, output)
        if args.model_root is None or args.model_version != "1.1":
            raise MissingBodyResources("Full-body mode requires --model-root and --model-version 1.1")
        # Never substitute the existing slim neutral backbone body model.
        files = find_gendered_models(args.model_root)
        source_manifest = args.model_root / "source.json"
        if source_manifest.is_file():
            source_data = json.loads(source_manifest.read_text())
            report["model_source_provenance"] = {
                "path": str(source_manifest), "sha256": sha256_file(source_manifest),
                **{key: source_data.get(key) for key in (
                    "source_type", "mirror_repo", "mirror_revision",
                    "official_archive_downloaded", "official_version_verified",
                    "official_file_identity_verified", "version_note")},
            }
        specifications = {g: inspect_model(g, p) for g, p in files.items()}
        record, scene, count, frame_ids = scene_record_and_frames(paths, args)
        prepared = []
        for body in scene["bodies"]:
            reference = body_motion_reference(body)
            path = args.motion_root / reference.relative_path
            animation = load_animation_frames(path, frame_ids, reference.start_frame)
            spec = specifications[animation["gender"]]
            if len(animation["betas"]) > spec.shape_capacity:
                raise ValueError("Motion betas exceed model shape capacity")
            # Check complete source coverage, not only preview frame positions.
            from motionttt.data.scene_geometry import source_motion_indices
            source_motion_indices(np.arange(count), reference.start_frame,
                                  animation["source_motion_frames"])
            prepared.append((body, reference, path, animation, spec))
        report.update({
            "resources_ready": True,
            "body_instances": len(prepared),
            "frame_ids": frame_ids.tolist(),
            "fps": 30.,
            "gender_matching_checked": True,
            "motion_full_scene_coverage_checked": True,
            "body_models": {
                g: {"path": str(s.path), "sha256": sha256_file(s.path),
                    "vertices": s.vertices,
                    "stored_shape_expression_components": s.stored_shape_expression_components,
                    "shape_capacity": s.shape_capacity}
                for g, s in specifications.items()
            },
        })
        if args.preflight_only:
            report["status"] = "resources_ready_geometry_not_executed"
            output.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report, indent=2))
            return 0
        import torch
        torch.set_num_threads(4)
        if args.device == "cuda":
            exposed = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if not exposed.startswith("GPU-") or "," in exposed or torch.cuda.device_count() != 1:
                raise ValueError("CUDA execution requires one explicitly selected GPU UUID")
            if not torch.cuda.is_available():
                raise ValueError("CUDA is unavailable")
            report["gpu_uuid_exposed"] = exposed
            report["gpu_name"] = torch.cuda.get_device_name(0)
        with np.load(record["camera"], allow_pickle=False) as cameras:
            transforms = camera_from_scene_world(
                cameras["camera_location_unreal_cm"][frame_ids],
                cameras["camera_yaw_pitch_roll_deg"][frame_ids],
            )
            intrinsics = cameras["K"][frame_ids]
            sizes = cameras["image_size"][frame_ids]
        video_frames, pts = selected_video_frames(record["video"], frame_ids)
        cached_models = {}
        preview_bodies = []
        checks = []
        started = time.perf_counter()
        for body, reference, motion_path, animation, spec in prepared:
            key = (spec.gender, len(animation["betas"]))
            if key not in cached_models:
                cached_models[key] = build_model(spec, key[1], len(frame_ids), args.device)
            model = cached_models[key]
            vertices, joints = generate_animation_geometry(model, animation, args.device)
            vertices_world = body_motion_to_scene_world(vertices, body)
            joints_world = body_motion_to_scene_world(joints, body)
            pixels, depth, valid = project_scene_points(vertices_world, transforms, intrinsics)
            joints_pixels, joints_depth, joints_valid = project_scene_points(joints_world, transforms, intrinsics)
            in_image = (valid & (pixels[..., 0] >= 0) & (pixels[..., 0] < sizes[:, None, 0])
                        & (pixels[..., 1] >= 0) & (pixels[..., 1] < sizes[:, None, 1]))
            body_joints = joints_pixels[:, :22]
            body_valid = joints_valid[:, :22]
            joints_in_image = (body_valid & (body_joints[..., 0] >= 0)
                               & (body_joints[..., 0] < sizes[:, None, 0])
                               & (body_joints[..., 1] >= 0)
                               & (body_joints[..., 1] < sizes[:, None, 1]))
            checks.append({
                "body": body["Body"],
                "motion": str(motion_path),
                "motion_sha256": sha256_file(motion_path),
                "gender": spec.gender,
                "num_betas": key[1],
                "source_frame_ids": animation["source_frame_ids"].tolist(),
                "mesh_shape": list(vertices.shape),
                "joints_shape": list(joints.shape),
                "all_geometry_finite": True,
                "minimum_vertex_depth_m": float(depth.min()),
                "vertex_positive_depth_fraction": float(valid.mean()),
                "vertex_in_image_fraction": float(in_image.mean()),
                "body_joint_in_image_fraction": float(joints_in_image.mean()),
                "body_joints_in_image_per_frame": joints_in_image.sum(axis=1).tolist(),
            })
            preview_bodies.append({
                "vertices_pixels": pixels, "vertices_positive_depth": valid,
                "joints_pixels": joints_pixels, "joints_positive_depth": joints_valid,
                "parents": model.parents.detach().cpu().numpy(),
            })
        if args.device == "cuda":
            torch.cuda.synchronize()
            report["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
        generation_seconds = time.perf_counter() - started
        preview = paths.asset(args.preview_path or "previews/bedlam_body_projection.png")
        preview.parent.mkdir(parents=True, exist_ok=True)
        render_preview(preview, video_frames, frame_ids, preview_bodies,
                       "BEDLAM motion with gender-matched SMPL-X projection — visual review required")
        report.update({
            "status": "reference_geometry_and_preview_generated",
            "geometry_generated": True,
            "generation_seconds_excluding_video_and_preview": generation_seconds,
            "video_pts_seconds": {str(k): v for k, v in pts.items()},
            "preview": str(preview),
            "checks": checks,
            "all_geometry_finite": True,
            "body_model_geometry_checked": True,
            "depth_and_image_bounds_are_diagnostics_only": True,
        })
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k not in ("checks", "body_models")}, indent=2))
        return 0
    except MissingBodyResources as error:
        report["status"] = "blocked_missing_official_resources"
        report["error"] = str(error)
        report["exit_code"] = 2
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return 2
    except Exception as error:
        report["status"] = "validation_failed"
        report["error_type"] = type(error).__name__
        report["error"] = str(error)
        report["exit_code"] = 1
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
