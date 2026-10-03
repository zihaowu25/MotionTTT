"""CPU-only BEDLAM body/sparse-camera QA; never produces training-ready data."""
import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motionttt.contracts import ObservationBundle, MotionLabels, MotionPrediction
from motionttt.paths import ProjectPaths
from motionttt.data.body_projection import (
    find_gendered_models, inspect_model, load_animation_frames, build_model,
    generate_animation_geometry, sha256_file,
)
from motionttt.data.clip_dataset import (
    save_observation_bundle, save_motion_labels, load_observation_bundle, load_motion_labels,
)
from motionttt.data.manifests import connected_source_groups, write_jsonl
from motionttt.data.preparation import bedlam_source_records, load_topology, _sparse_surface
from motionttt.data.scene_geometry import (
    body_motion_reference, body_motion_to_scene_world, camera_from_scene_world,
    project_scene_points, source_motion_indices,
)
from motionttt.evaluation.metrics import evaluate_prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/data/bedlam_pilot.json")
    parser.add_argument("--paths")
    parser.add_argument("--output-dir", default="BEDLAM/diagnostics/gendered_geometry_v1")
    parser.add_argument("--report-path", default="diagnostics/vt3_all_body_geometry_checks.json")
    parser.add_argument("--frames-per-source", type=int, default=4)
    args = parser.parse_args()
    paths = ProjectPaths.load(args.paths)
    config = json.loads(Path(args.config).read_text())
    if config.get("model_version") != "1.1":
        raise ValueError("Declare expected model version 1.1; file identity verification is recorded separately")
    if args.frames_per_source < 2 or args.frames_per_source > 8:
        raise ValueError("Use 2..8 sampled real source frames for CPU QA")
    output = paths.dataset(args.output_dir)
    if not output.is_relative_to(paths.dataset_root / "BEDLAM/diagnostics"):
        raise ValueError("Geometry QA must stay in the separate BEDLAM/diagnostics directory")
    manifest = output / "manifests/geometry_clips.jsonl"
    if manifest.exists():
        raise FileExistsError("Preserve completed QA; use a fresh output-dir")
    report_path = paths.asset(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    sources = bedlam_source_records(config, paths)
    groups = connected_source_groups(sources)
    model_root = paths.asset(config["model_root"])
    specs = {g: inspect_model(g, p) for g, p in find_gendered_models(model_root).items()}
    model_hashes = {g: sha256_file(s.path) for g, s in specs.items()}
    provenance_path = model_root / "source.json"
    raw_provenance = json.loads(provenance_path.read_text()) if provenance_path.is_file() else {}
    model_provenance = {key: raw_provenance.get(key) for key in (
        "source_type", "mirror_repo", "mirror_revision", "official_version_verified",
        "official_file_identity_verified", "version_note")}
    model_provenance["source_manifest_sha256"] = sha256_file(provenance_path) if provenance_path.is_file() else None
    mapping, regressor, weights, parts, topology = load_topology(config, paths, output)
    rows, checks, model_cache, scene_cache = [], [], {}, {}
    beta_counts = {}
    started = time.perf_counter()
    for index, source in enumerate(sources):
        record = source["scene_record"]
        count = int(record["frames"])
        ids = np.unique(np.linspace(0, count - 1, args.frames_per_source, dtype=np.int64))
        reference = body_motion_reference(source["body"])
        animation = load_animation_frames(source["motion"], ids, reference.start_frame)
        source_motion_indices(np.arange(count), reference.start_frame, animation["source_motion_frames"])
        spec = specs[animation["gender"]]
        key = (spec.gender, len(animation["betas"]), len(ids))
        beta_counts[str(key[1])] = beta_counts.get(str(key[1]), 0) + 1
        if key not in model_cache:
            model_cache[key] = build_model(spec, key[1], len(ids), "cpu")
        full, _ = generate_animation_geometry(model_cache[key], animation, "cpu")
        full_scene = body_motion_to_scene_world(full, source["body"])
        sparse_scene = _sparse_surface(mapping, full_scene)
        if record["camera"] not in scene_cache:
            with np.load(record["camera"], allow_pickle=False) as cameras:
                scene_cache[record["camera"]] = {
                    "camera": camera_from_scene_world(cameras["camera_location_unreal_cm"],
                                                     cameras["camera_yaw_pitch_roll_deg"]),
                    "K": cameras["K"].copy(), "sizes": cameras["image_size"].copy(),
                    "timestamps": cameras["timestamps"].copy(), "frame_ids": cameras["frame_ids"].copy()}
        cam = scene_cache[record["camera"]]
        if not np.array_equal(cam["frame_ids"][ids], ids):
            raise ValueError("Video/camera frame correspondence is not direct")
        cw = cam["camera"][ids]
        k = cam["K"][ids]
        first = torch.as_tensor(cw[0], dtype=torch.float32)
        sparse_reference = sparse_scene @ first[:3, :3].T + first[:3, 3]
        camera_reference = cw @ np.linalg.inv(cw[0])
        direct_uv, depth, positive = project_scene_points(sparse_scene.numpy(), cw, k)
        reference_uv, _, _ = project_scene_points(sparse_reference.numpy(), camera_reference, k)
        comparable = positive & np.isfinite(reference_uv).all(-1)
        projection_error = (float(np.linalg.norm(direct_uv[comparable] - reference_uv[comparable], axis=-1).max())
                            if comparable.any() else None)
        camera_points_direct = sparse_scene.numpy() @ np.swapaxes(cw[:, :3, :3], -1, -2) + cw[:, None, :3, 3]
        camera_points_reference = (sparse_reference.numpy() @ np.swapaxes(camera_reference[:, :3, :3], -1, -2)
                                   + camera_reference[:, None, :3, 3])
        camera_error_m = float(np.abs(camera_points_direct - camera_points_reference).max())
        if camera_error_m > 2e-5 or (projection_error is not None and projection_error > .02):
            raise ValueError("First-camera conversion exceeds declared float32 numerical tolerance")
        root = torch.einsum("n,tnc->tc", weights, sparse_reference)
        joints = torch.einsum("jn,tnc->tjc", regressor, sparse_reference)
        labels = MotionLabels(sparse_reference, torch.ones(len(ids), 595, dtype=torch.bool),
                              root, torch.ones(len(ids), dtype=torch.bool),
                              joints, torch.ones(len(ids), 21, dtype=torch.bool)).validate()
        clip_id = source["clip_id"] + "/geometry-qa"
        obs = ObservationBundle(
            clip_id, source["person_id"], groups[index],
            torch.as_tensor(reference_uv, dtype=torch.float32), torch.zeros(len(ids), 595),
            torch.zeros(len(ids), 595, dtype=torch.bool),
            torch.as_tensor(k, dtype=torch.float32),
            torch.as_tensor(camera_reference, dtype=torch.float32),
            torch.as_tensor(cam["sizes"][ids], dtype=torch.float32),
            torch.as_tensor(cam["timestamps"][ids], dtype=torch.float64),
            torch.as_tensor(ids, dtype=torch.int64), torch.ones(len(ids), dtype=torch.bool),
            weights, joint_regressor=regressor,
            rgb_paths=tuple(str(record["video"]) + "#frame=" + str(int(i)) for i in ids),
            metadata=dict(topology, diagnostic_only=True, dataset="BEDLAM_geometry_qa",
                          protocol="body_geometry_qa_only", observation_protocol="GT_projection_QA_not_detector",
                          timestamps_verified=True, reliable_observations_present=False,
                          reliability_source="none_geometry_qa", reliability_is_diagnostic=True,
                          world_reference="clip_first_camera", units="m",
                          model_files_sha256=model_hashes, model_source_provenance=model_provenance,
                          model_version_declared="1.1", body_parts_path=str(paths.asset("topology/declared_body_parts.json")))
        ).validate()
        stem = clip_id.replace("/", "--")
        op, lp = output / "observations" / (stem + ".npz"), output / "labels" / (stem + ".npz")
        save_observation_bundle(obs, op); save_motion_labels(labels, lp, obs.frame_ids)
        restored_obs = load_observation_bundle(op); restored_labels = load_motion_labels(lp, restored_obs.frame_ids)
        step = torch.cat((torch.zeros_like(root[:1]), root[1:] - root[:-1]))
        pred = MotionPrediction(sparse_reference - root[:, None], step, root, sparse_reference, joints)
        metrics = evaluate_prediction(pred, restored_labels, restored_obs)
        if metrics["world_pve_mm"] != 0:
            raise ValueError("Saved reference mesh roundtrip failed")
        inside = (positive & (direct_uv[..., 0] >= 0) & (direct_uv[..., 0] < cam["sizes"][ids, None, 0])
                  & (direct_uv[..., 1] >= 0) & (direct_uv[..., 1] < cam["sizes"][ids, None, 1]))
        rows.append({**{key: source[key] for key in ("source_motion_id", "recording_id", "person_group_id",
                                                   "person_id", "camera_group_id")},
                     "dataset": "BEDLAM_geometry_qa", "clip_id": clip_id, "source_group": groups[index],
                     "split": "diagnostic", "diagnostic_only": True, "training_ready": False,
                     "optimization_debug_ready": False, "projection_review_verified": False,
                     "observations": str(op), "labels": str(lp),
                     "observations_sha256": sha256_file(op), "labels_sha256": sha256_file(lp),
                     "frame_count": len(ids), "num_points": 595,
                     "observation_protocol": "GT_projection_QA_not_detector"})
        checks.append({"source_clip_id": source["clip_id"], "gender": spec.gender,
                       "frame_ids": ids.tolist(), "source_frame_ids": animation["source_frame_ids"].tolist(),
                       "minimum_sparse_depth_m": float(depth.min()),
                       "sparse_positive_depth_fraction": float(positive.mean()),
                       "sparse_in_image_fraction": float(inside.mean()),
                       "first_camera_algebra_max_position_error_m": camera_error_m,
                       "first_camera_algebra_max_projection_error_pixels": projection_error,
                       "label_npz_roundtrip_world_pve_mm": metrics["world_pve_mm"]})
        if (index + 1) % 25 == 0:
            print("checked", index + 1, "/", len(sources), flush=True)
    write_jsonl(manifest, rows)
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "server": "kml-gpu-vt3", "device": "cpu",
              "status": "body_and_sparse_reference_geometry_QA_completed",
              "source_records_checked": len(checks), "source_groups": len(set(groups.values())),
              "all_gender_matched": True, "motion_beta_counts": beta_counts, "poses_per_motion": 165,
              "samples_per_source": args.frames_per_source, "all_geometry_finite": True,
              "max_first_camera_position_error_m": max(x["first_camera_algebra_max_position_error_m"] for x in checks),
              "max_first_camera_projection_error_pixels": max(x["first_camera_algebra_max_projection_error_pixels"] or 0 for x in checks),
              "minimum_sparse_depth_m": min(x["minimum_sparse_depth_m"] for x in checks),
              "geometry_manifest": str(manifest), "geometry_manifest_sha256": sha256_file(manifest),
              "observations_and_labels_separate": True, "source_group_split": "diagnostic_only",
              "reliable_observations_present": False, "GT_projection_is_only_geometry_QA": True,
              "model_files_sha256": model_hashes, "model_source_provenance": model_provenance,
              "topology": topology, "checks": checks, "generation_seconds": time.perf_counter() - started,
              "body_model_geometry_checked": True, "RGB_GT_alignment_verified": False,
              "occlusion_visibility_verified": False, "training_ready": False, "method_benefit_evidence": False}
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "checks"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
