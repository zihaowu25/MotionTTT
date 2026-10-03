"""Source grouping, reviewed real-data preparation, and isolated math debug data."""
from dataclasses import replace
import json
from pathlib import Path
import re

import numpy as np
import torch

from motionttt.contracts import ObservationBundle, MotionLabels
from motionttt.data.body_projection import (
    MissingBodyResources, find_gendered_models, inspect_model, load_animation_frames,
    build_model, generate_animation_geometry,
)
from motionttt.data.clip_dataset import save_observation_bundle, save_motion_labels
from motionttt.data.manifests import (
    canonical_hash, read_jsonl, sha256_file, split_source_groups, write_jsonl,
)
from motionttt.data.scene_geometry import (
    body_motion_reference, body_motion_to_scene_world, camera_from_scene_world,
)


def _json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _dataset_path(paths, value):
    path = Path(value)
    if path.is_absolute():
        if ".." in path.parts or not path.is_relative_to(paths.dataset_root):
            raise ValueError("Dataset paths must stay beneath dataset_root")
        return path
    return paths.dataset(value)


def _asset_path(paths, value):
    path = Path(value)
    if path.is_absolute():
        if ".." in path.parts or not path.is_relative_to(paths.assets_root):
            raise ValueError("Asset paths must stay beneath assets_root")
        return path
    return paths.asset(value)


def _idempotent_jsonl(path, records):
    path = Path(path)
    text = "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in records)
    if path.exists():
        if path.read_text() != text:
            raise FileExistsError("Preparation identity changed; select a new output directory")
        return
    write_jsonl(path, records)


def body_parts_for_points(num_points):
    parts = {}
    for index, points in enumerate(np.array_split(np.arange(num_points), min(4, num_points))):
        parts["part_" + str(index)] = points.tolist()
    return parts


def prepare_synthetic_debug(config, paths):
    """Independent mathematical clips for interface/gradient tests, never evidence."""
    output = _dataset_path(paths, config.get("output_dir", "MotionTTT-debug/prepared/synthetic_v2"))
    if not output.is_relative_to(paths.dataset_root / "MotionTTT-debug"):
        raise ValueError("synthetic_debug must use the separate MotionTTT-debug dataset directory")
    manifest = output / "manifests/clips.jsonl"
    if manifest.exists():
        raise FileExistsError("Synthetic debug data already exists; reuse its manifest or choose a new directory")
    count = int(config.get("num_clips", 8)); length = int(config.get("clip_length", 24))
    points = int(config.get("num_points", 12)); fps = float(config.get("fps", 30.))
    seed = int(config.get("seed", 7))
    if count < 2 or length < 4 or points < 4 or fps <= 0:
        raise ValueError("Debug data needs >=2 clips, >=4 frames/points and positive FPS")
    parts = body_parts_for_points(points)
    vertex_to_part = [0] * points
    for part_index, indices in enumerate(parts.values()):
        for vertex in indices:
            vertex_to_part[vertex] = part_index
    partition = dict(parts, vertex_to_part=vertex_to_part, num_parts=len(parts),
                     group_names=list(parts),
                     partition_source="synthetic contiguous point-index groups",
                     anatomical_ground_truth=False, diagnostic_only=True)
    _json(output / "metadata/body_parts.json", partition)
    rng = np.random.default_rng(seed)
    sources = [{
        "dataset": "synthetic_debug", "clip_id": f"synthetic-{index:04d}",
        "source_motion_id": f"math-motion-{seed}-{index}",
        "recording_id": f"math-recording-{seed}-{index}",
        "person_group_id": f"math-person-{seed}-{index}",
        "person_id": f"math-person-{index}",
        "camera_group_id": f"math-camera-{seed}-{index}",
        "diagnostic_only": True,
    } for index in range(count)]
    sources, split_report = split_source_groups(sources, config.get("split_fractions"), seed)
    rows = []
    for index, source in enumerate(sources):
        time = np.arange(length, dtype=np.float64) / fps
        phase = rng.uniform(0., 2 * np.pi)
        base = rng.normal(size=(points, 3)) * [.25, .5, .15]
        base[0] = 0.
        root = np.stack((.08 * np.sin(time * 1.7 + phase),
                         .03 * np.cos(time * 1.1 + phase),
                         5. + .05 * np.sin(time + phase)), -1)
        mesh = base[None].repeat(length, axis=0)
        oscillation = np.sin(time[:, None] * (1. + np.arange(points)[None] / points) + phase)
        mesh[:, :, 0] += .04 * oscillation
        mesh[:, :, 1] += .025 * oscillation
        mesh[:, 0] = 0.; mesh += root[:, None]
        k = np.repeat(np.array([[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]])[None], length, 0)
        camera = np.repeat(np.eye(4)[None], length, 0)
        uv = np.einsum("tij,tnj->tni", k, mesh)
        uv = uv[..., :2] / mesh[..., 2:]
        uv += rng.normal(scale=float(config.get("observation_noise_px", .15)), size=uv.shape)
        weights = np.zeros(points, np.float32); weights[0] = 1.
        joints = min(6, points)
        regressor = np.eye(points, dtype=np.float32)[:joints]
        metadata = {
            "diagnostic_only": True, "dataset": "synthetic_debug",
            "protocol": "synthetic_math", "observation_protocol": "synthetic_debug_math",
            "timestamps_verified": True, "reliability_source": "analytic_unoccluded_math_points",
            "reliability_is_diagnostic": True,
            "camera_source": "synthetic_debug_known_camera",
            "topology": "synthetic_math_points_" + str(points),
            "world_reference": "first_camera", "units": "m",
            "body_parts": parts, "body_parts_path": str(output / "metadata/body_parts.json"),
            "root_definition": "synthetic point 0",
            "visibility_source": "analytic_unoccluded_math_points",
            "not_human_dataset": True,
        }
        obs = ObservationBundle(
            clip_id=source["clip_id"], person_id=source["person_id"], source_group=source["source_group"],
            uv=torch.from_numpy(uv.astype(np.float32)), confidence=torch.ones(length, points),
            reliable_visible=torch.ones(length, points, dtype=torch.bool),
            K=torch.from_numpy(k.astype(np.float32)), T_camera_from_world=torch.from_numpy(camera.astype(np.float32)),
            image_size=torch.tensor([[640., 480.]]).repeat(length, 1),
            timestamps=torch.from_numpy(time), frame_ids=torch.arange(length),
            frame_valid=torch.ones(length, dtype=torch.bool), root_weights=torch.from_numpy(weights),
            joint_regressor=torch.from_numpy(regressor), metadata=metadata,
        ).validate()
        labels = MotionLabels(
            mesh_world=torch.from_numpy(mesh.astype(np.float32)), label_valid=torch.ones(length, points, dtype=torch.bool),
            root_world=torch.from_numpy(root.astype(np.float32)), root_valid=torch.ones(length, dtype=torch.bool),
            joints_world=torch.from_numpy(np.einsum("jn,tnc->tjc", regressor, mesh).astype(np.float32)),
            joint_valid=torch.ones(length, joints, dtype=torch.bool),
        ).validate()
        obs_path = output / "observations" / (source["clip_id"] + ".npz")
        labels_path = output / "labels" / (source["clip_id"] + ".npz")
        save_observation_bundle(obs, obs_path); save_motion_labels(labels, labels_path, obs.frame_ids)
        rows.append(dict(source, observations=str(obs_path), labels=str(labels_path),
                         observations_sha256=sha256_file(obs_path), labels_sha256=sha256_file(labels_path),
                         frame_count=length, num_points=points, observation_protocol="synthetic_debug_math",
                         training_ready=False, optimization_debug_ready=True, projection_review_verified=False))
    write_jsonl(manifest, rows)
    report = {
        "mode": "synthetic_debug", "manifest": str(manifest), "clips": len(rows),
        "split": split_report, "diagnostic_only": True, "optimization_debug_ready": True,
        "training_ready": False, "method_benefit_evidence": False,
        "observations_and_labels_separate": True, "config_hash": canonical_hash(config),
    }
    _json(output / "manifests/preparation.json", report)
    return report


def bedlam_source_records(config, paths):
    manifest = _dataset_path(paths, config["source_manifest"])
    motion_root = _dataset_path(paths, config["motion_root"])
    records = []
    manifest_digest = sha256_file(manifest)
    motion_digests = {}
    for scene_record in read_jsonl(manifest):
        scene = json.loads(Path(scene_record["scene"]).read_text())
        for body in scene["bodies"]:
            reference = body_motion_reference(body)
            motion_path = motion_root / reference.relative_path
            if not motion_path.is_file():
                raise MissingBodyResources("Required source motion is missing: " + str(motion_path))
            with np.load(motion_path, allow_pickle=False) as arrays:
                info = arrays["motion_info"].tolist()
                if len(info) < 3 or not info[2]:
                    raise ValueError("Motion info lacks original AMASS source provenance")
                original_path = str(info[2]).replace("\\", "/")
                source_motion = original_path.split("smplx_neutral/", 1)[-1]
                gender = str(arrays["gender"].item())
                shape_count = len(arrays["betas"])
                fps = float(arrays["mocap_frame_rate"])
                if not np.isclose(fps, 30.):
                    raise ValueError("Expected matching 30fps BEDLAM animations")
            batch = scene_record["source_rendering_batch"]; sequence = scene_record["sequence"]
            recording = batch + "/" + sequence
            person = reference.subject.split("_posed_", 1)[0]
            records.append({
                "dataset": "BEDLAM", "clip_id": recording + "/" + body["Body"],
                "source_motion_id": source_motion, "recording_id": recording,
                "person_group_id": person, "person_id": reference.subject,
                "camera_group_id": recording, "camera_id": recording + "/camera",
                "body": body, "scene_record": scene_record, "motion": str(motion_path),
                "motion_sha256": motion_digests.setdefault(str(motion_path), sha256_file(motion_path)) if str(motion_path) not in motion_digests else motion_digests[str(motion_path)], "motion_info": info,
                "gender": gender, "num_betas": shape_count, "source_manifest_sha256": manifest_digest,
                "diagnostic_only": False,
            })
    return records


def load_topology(config, paths, output):
    """Only explicitly configured trusted external mapping files are loaded."""
    import joblib
    root = _asset_path(paths, config["topology_root"])
    mapping_path, joints_path, parts_path = (root / "smplx_to_lod6.pkl", root / "lod6_to_joints.pt",
                                            root / "lod6_part.json")
    mapping = joblib.load(mapping_path).cpu().float()
    regressor = torch.load(joints_path, map_location="cpu", weights_only=False).to_dense().float()
    if mapping.shape != (595, 10475) or regressor.shape != (21, 595):
        raise ValueError("Unexpected configured sparse topology dimensions")
    if mapping.layout != torch.strided:
        mapping = mapping.to_sparse_coo().coalesce()
        sums = torch.sparse.sum(mapping, dim=1).to_dense()
    else:
        sums = mapping.sum(1)
    if not torch.allclose(sums, torch.ones(595), atol=1e-4):
        raise ValueError("Surface mapping rows must preserve translations")
    if not torch.allclose(regressor.sum(1), torch.ones(21), atol=1e-4):
        raise ValueError("Joint mapping rows must preserve translations")
    root_index = int(config.get("root_joint_index", 12))
    weights = regressor[root_index]
    parts = json.loads(parts_path.read_text())
    for key, indices in parts.items():
        if any(not isinstance(i, int) or i < 0 or i >= 595 for i in indices):
            raise ValueError("Invalid topology part indices")
    provenance = {
        "topology": "external_sparse_surface_595", "root_joint_index": root_index,
        "mapping_sha256": sha256_file(mapping_path), "joint_regressor_sha256": sha256_file(joints_path),
        "body_parts_sha256": sha256_file(parts_path),
        "upstream_repository": "https://github.com/facebookresearch/DuoMo",
        "upstream_commit": "cfc1cdc44368228438ff579158f19e135173fa42",
    }
    _json(output / "metadata/body_parts.json", parts)
    _json(output / "metadata/topology_provenance.json", provenance)
    return mapping, regressor, weights, parts, provenance


def _sparse_surface(mapping, vertices):
    tensor = torch.as_tensor(vertices, dtype=torch.float32)
    flat = tensor.permute(1, 0, 2).reshape(10475, -1)
    mapped = mapping @ flat if mapping.layout == torch.strided else torch.sparse.mm(mapping, flat)
    return mapped.reshape(595, len(vertices), 3).permute(1, 0, 2).contiguous()


def _raster_depth(camera_meshes, faces, intrinsics, image_size, width=320):
    """CPU body-only z-buffer, independent of projected target vertex membership.

    Excludes external environment/clothing occluders and is an idealized oracle
    visibility protocol. It cannot label natural RGB occlusion for main trials.
    """
    original_width, original_height = [int(x) for x in image_size]
    scale = width / original_width; height = max(1, int(round(original_height * scale)))
    depth = np.full((height, width), np.inf, dtype=np.float64)
    for vertices in camera_meshes:
        projected = vertices @ intrinsics.T
        positive = vertices[:, 2] > 1e-6
        uv = projected[:, :2] / np.maximum(vertices[:, 2:], 1e-6) * scale
        triangles = uv[faces]; z = vertices[faces, 2]
        candidate = positive[faces].all(1)
        low = np.ceil(triangles.min(1) - .5).astype(np.int64)
        high = np.floor(triangles.max(1) - .5).astype(np.int64)
        candidate &= (high[:, 0] >= 0) & (high[:, 1] >= 0) & (low[:, 0] < width) & (low[:, 1] < height)
        for index in np.flatnonzero(candidate):
            a, b, c = triangles[index]
            denominator = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(denominator) < 1e-10:
                continue
            xmin, ymin = np.maximum(low[index], 0)
            xmax, ymax = np.minimum(high[index], [width - 1, height - 1])
            if xmax < xmin or ymax < ymin:
                continue
            x, y = np.meshgrid(np.arange(xmin, xmax + 1) + .5, np.arange(ymin, ymax + 1) + .5)
            wa = ((b[1] - c[1]) * (x - c[0]) + (c[0] - b[0]) * (y - c[1])) / denominator
            wb = ((c[1] - a[1]) * (x - c[0]) + (a[0] - c[0]) * (y - c[1])) / denominator
            wc = 1. - wa - wb
            inside = (wa >= -1e-8) & (wb >= -1e-8) & (wc >= -1e-8)
            inverse_depth = wa / z[index, 0] + wb / z[index, 1] + wc / z[index, 2]
            values = np.where(inside & (inverse_depth > 0), 1. / np.maximum(inverse_depth, 1e-12), np.inf)
            region = depth[ymin:ymax + 1, xmin:xmax + 1]
            np.minimum(region, values, out=region)
    return depth, scale


def oracle_surface_observations(sparse_camera, full_camera_bodies, faces, k, sizes, config):
    uv_h = np.einsum("tij,tnj->tni", k, sparse_camera)
    depth = sparse_camera[..., 2]
    uv = uv_h[..., :2] / np.maximum(depth[..., None], 1e-6)
    visible = np.zeros(depth.shape, dtype=bool)
    tolerance = float(config.get("oracle_depth_tolerance_m", .03))
    for frame in range(len(sparse_camera)):
        buffer, scale = _raster_depth([body[frame] for body in full_camera_bodies], faces, k[frame],
                                     sizes[frame], int(config.get("oracle_raster_width", 320)))
        pixel = np.floor(uv[frame] * scale).astype(np.int64)
        in_image = ((pixel[:, 0] >= 0) & (pixel[:, 0] < buffer.shape[1])
                    & (pixel[:, 1] >= 0) & (pixel[:, 1] < buffer.shape[0]) & (depth[frame] > 0))
        selected = np.flatnonzero(in_image)
        reference = buffer[pixel[selected, 1], pixel[selected, 0]]
        visible[frame, selected] = np.isfinite(reference) & (depth[frame, selected] <= reference + tolerance)
    return uv.astype(np.float32), visible


def _projection_review(config, paths, source_manifest_hash, topology, specs):
    path_value = config.get("projection_review")
    if not path_value:
        return False, {"reason": "projection_review evidence is required"}
    path = _asset_path(paths, path_value)
    if not path.is_file():
        return False, {"reason": "projection_review file is missing"}
    value = json.loads(path.read_text())
    if not value.get("approved") or not value.get("reviewer"):
        return False, {"reason": "review evidence must explicitly name an approving reviewer"}
    if value.get("source_manifest_sha256") != source_manifest_hash:
        return False, {"reason": "review source manifest hash does not match"}
    if value.get("mapping_sha256") != topology["mapping_sha256"]:
        return False, {"reason": "review mapping hash does not match"}
    expected_models = {g: sha256_file(spec.path) for g, spec in specs.items()}
    if value.get("model_sha256") != expected_models:
        return False, {"reason": "review model hashes do not match"}
    previews = value.get("previews", [])
    if not previews:
        return False, {"reason": "review must reference inspected projection previews"}
    for item in previews:
        preview = _asset_path(paths, item["path"])
        if not preview.is_file() or sha256_file(preview) != item["sha256"]:
            return False, {"reason": "review preview is missing or its hash differs"}
    return True, {"path": str(path), "sha256": sha256_file(path), "reviewer": value["reviewer"]}


def _bedlam_window_geometry(source, scene_sources, specs, mapping, start, stop, model_cache):
    """Shared real-data conversion used by formal preparation and geometry QA."""
    record = source["scene_record"]
    if start < 0 or stop <= start or stop > int(record["frames"]):
        raise ValueError("Window lies outside the actual source video")
    with np.load(record["camera"], allow_pickle=False) as cameras:
        full_camera = camera_from_scene_world(cameras["camera_location_unreal_cm"],
                                             cameras["camera_yaw_pitch_roll_deg"])
        k_full, sizes_full = cameras["K"].copy(), cameras["image_size"].copy()
        timestamps_full, frame_ids_full = cameras["timestamps"].copy(), cameras["frame_ids"].copy()
    ids = frame_ids_full[start:stop]
    full_camera_bodies, source_sparse, sparse_camera, faces = [], None, None, None
    for body_source in scene_sources:
        reference = body_motion_reference(body_source["body"])
        animation = load_animation_frames(body_source["motion"], ids, reference.start_frame)
        spec = specs[animation["gender"]]
        key = (spec.gender, len(animation["betas"]), len(ids))
        if key not in model_cache:
            model_cache[key] = build_model(spec, key[1], len(ids), "cpu")
        model = model_cache[key]
        vertices, _ = generate_animation_geometry(model, animation, "cpu")
        scene_vertices = body_motion_to_scene_world(vertices, body_source["body"])
        camera_vertices = (scene_vertices @ np.swapaxes(full_camera[start:stop, :3, :3], -1, -2)
                           + full_camera[start:stop, None, :3, 3])
        full_camera_bodies.append(camera_vertices)
        faces = np.asarray(model.faces)
        if body_source["clip_id"] == source["clip_id"]:
            sparse_scene = _sparse_surface(mapping, scene_vertices)
            first = torch.as_tensor(full_camera[start], dtype=torch.float32)
            source_sparse = sparse_scene @ first[:3, :3].T + first[:3, 3]
            sparse_camera = (sparse_scene.numpy() @ np.swapaxes(full_camera[start:stop, :3, :3], -1, -2)
                             + full_camera[start:stop, None, :3, 3])
    if source_sparse is None:
        raise ValueError("Scene generation omitted the target person")
    return {
        "source_sparse": source_sparse, "sparse_camera": sparse_camera,
        "full_camera_bodies": full_camera_bodies, "faces": faces,
        "camera_reference": full_camera[start:stop] @ np.linalg.inv(full_camera[start]),
        "K": k_full[start:stop], "image_size": sizes_full[start:stop],
        "timestamps": timestamps_full[start:stop], "frame_ids": ids,
    }


def _bedlam_window_labels(window, regressor, weights):
    sparse = window["source_sparse"]
    root = torch.einsum("n,tnc->tc", weights, sparse)
    joints = torch.einsum("jn,tnc->tjc", regressor, sparse)
    return MotionLabels(sparse, torch.ones(sparse.shape[:2], dtype=torch.bool),
                        root, torch.ones(len(sparse), dtype=torch.bool),
                        joints, torch.ones(joints.shape[:2], dtype=torch.bool)).validate()


def _select_preparation_sources(grouped, config):
    maximum = int(config.get("max_source_records", 0))
    if maximum < 0:
        raise ValueError("max_source_records must be nonnegative; zero means all scoped sources")
    if not maximum:
        return list(grouped)
    by_split = {name: [row for row in grouped if row["split"] == name]
                for name, fraction in config.get("split_fractions", {"train": .8, "validation": .2}).items()
                if fraction > 0}
    selected = []
    while len(selected) < maximum and any(by_split.values()):
        for values in by_split.values():
            if values and len(selected) < maximum:
                selected.append(values.pop(0))
    return selected


def _planned_bedlam_windows(selected, config):
    length = int(config.get("clip_length", 120))
    stride = int(config.get("stride", length))
    if length < 4 or stride <= 0:
        raise ValueError("Invalid temporal window")
    keep_short = bool(config.get("keep_short", True))
    source_counts, clip_counts = {}, {}
    for row in selected:
        split = row["split"]
        source_counts[split] = source_counts.get(split, 0) + 1
        frames = int(row["scene_record"]["frames"])
        windows = 0 if frames < length and not keep_short else len(range(0, max(1, frames - length + 1), stride))
        clip_counts[split] = clip_counts.get(split, 0) + windows
    return {"selected_source_records": len(selected), "sources_per_split": source_counts,
            "predicted_clips_per_split": clip_counts, "predicted_total_clips": sum(clip_counts.values()),
            "clip_length": length, "stride": stride, "keep_short": keep_short,
            "prediction_only_not_generated": True}


def prepare_bedlam(config, paths, metadata_group_only=False):
    output = _dataset_path(paths, config.get("output_dir", "BEDLAM/prepared/pilot_v1"))
    all_sources = bedlam_source_records(config, paths)
    selected_sequences = set(config.get("sequences", []))
    available_sequences = {row["scene_record"]["sequence"] for row in all_sources}
    if selected_sequences - available_sequences:
        raise ValueError("Selected sequence is absent from the source manifest")
    # An explicit source subset is selected before grouping; unused bridge
    # recordings do not belong to either train or validation.
    sources = [row for row in all_sources
               if not selected_sequences or row["scene_record"]["sequence"] in selected_sequences]
    if not sources:
        raise ValueError("No source records match the selected scope")
    grouped, split_report = split_source_groups(sources, config.get("split_fractions"), int(config.get("seed", 7)))
    if not split_report["all_requested_splits_nonempty"]:
        split_report["candidate_groups_per_split"] = split_report["groups_per_split"]
        split_report["candidate_records_per_split"] = split_report["records_per_split"]
        split_report["groups_per_split"] = {"unassigned": split_report["independent_source_groups"]}
        split_report["records_per_split"] = {"unassigned": len(grouped)}
        for row in grouped:
            row["split"] = "unassigned"
    _idempotent_jsonl(output / "manifests/source_records.jsonl", grouped)
    report = {
        "mode": "bedlam_metadata_group_only" if metadata_group_only else "bedlam_preparation",
        "source_records": len(grouped), "split": split_report,
        "source_scope": {"selection_before_grouping": True, "selected_sequences": sorted(selected_sequences),
                         "available_records": len(all_sources), "excluded_records": len(all_sources) - len(sources)},
        "source_manifest": str(output / "manifests/source_records.jsonl"),
        "split_ready": split_report["all_requested_splits_nonempty"],
        "training_ready": False, "exit_code": 0 if split_report["all_requested_splits_nonempty"] else 2,
        "blocking_reasons": [], "config_hash": canonical_hash(config),
    }
    selected = _select_preparation_sources(grouped, config)
    report["planned_output"] = _planned_bedlam_windows(selected, config)
    if not report["split_ready"]:
        report["blocking_reasons"].append("Strict source grouping cannot form all requested train/dev splits")
    if metadata_group_only:
        _json(output / "manifests/preparation.json", report)
        return report
    model_root = _asset_path(paths, config["model_root"])
    try:
        models = find_gendered_models(model_root)
        specs = {g: inspect_model(g, p) for g, p in models.items()}
    except MissingBodyResources as error:
        report["blocking_reasons"].append(str(error)); report["exit_code"] = 2
        _json(output / "manifests/preparation.json", report)
        return report
    if config.get("model_version") != "1.1":
        raise ValueError("Require explicitly declared SMPL-X model_version 1.1")
    source_metadata_path = model_root / "source.json"
    source_metadata = json.loads(source_metadata_path.read_text()) if source_metadata_path.is_file() else {}
    model_provenance = {
        "model_version_declared": config["model_version"],
        "model_version_independently_verified": bool(source_metadata.get("official_version_verified", False)),
        "model_source_manifest_sha256": sha256_file(source_metadata_path) if source_metadata_path.is_file() else None,
        "model_source": {key: source_metadata.get(key) for key in (
            "source_type", "mirror_repo", "mirror_revision", "official_archive_downloaded",
            "official_version_verified", "official_file_identity_verified", "version_note")},
        "body_models_sha256": {g: sha256_file(spec.path) for g, spec in specs.items()},
    }
    report["model_provenance"] = model_provenance
    mapping, regressor, weights, parts, topology = load_topology(config, paths, output)
    topology.update(model_provenance)
    _json(output / "metadata/topology_provenance.json", topology)
    source_hash = sources[0]["source_manifest_sha256"]
    reviewed, review = _projection_review(config, paths, source_hash, topology, specs)
    report["projection_review_verified"] = reviewed; report["projection_review"] = review
    if not reviewed:
        report["blocking_reasons"].append(review["reason"])
    mode = config.get("observation_mode", "detector")
    if mode not in ("detector", "oracle_body_raster"):
        raise ValueError("Unknown observation mode")
    detections = {}
    if mode == "detector":
        observation_manifest = config.get("observation_manifest")
        if not observation_manifest:
            report["blocking_reasons"].append("Frozen detector observation manifest is required")
        else:
            detections = {r["source_clip_id"]: r for r in read_jsonl(_dataset_path(paths, observation_manifest))}
    if report["blocking_reasons"]:
        report["exit_code"] = 2
        _json(output / "manifests/preparation.json", report)
        return report
    length = int(config.get("clip_length", 120)); stride = int(config.get("stride", length))
    if length < 4 or stride <= 0:
        raise ValueError("Invalid temporal window")
    requested_splits = [name for name, fraction in config.get("split_fractions", {"train": .8, "validation": .2}).items()
                        if fraction > 0]
    if any(not any(row["split"] == name for row in selected) for name in requested_splits):
        report["blocking_reasons"].append("Selected source subset cannot populate all requested splits")
        report["exit_code"] = 2
        _json(output / "manifests/preparation.json", report)
        return report
    if mode == "detector":
        for source in selected:
            detection = detections.get(source["clip_id"])
            if not detection or not detection.get("reliability_verified") or not detection.get("extraction_provenance"):
                report["blocking_reasons"].append("Missing qualified detector stream: " + source["clip_id"])
                continue
            detection_path = _dataset_path(paths, detection["path"])
            if not detection_path.is_file() or sha256_file(detection_path) != detection["sha256"]:
                report["blocking_reasons"].append("Detector stream checksum mismatch: " + source["clip_id"])
    if report["blocking_reasons"]:
        report["exit_code"] = 2
        _json(output / "manifests/preparation.json", report)
        return report
    if config.get("preflight_only"):
        report["preflight_ready"] = True; report["exit_code"] = 0
        _json(output / "manifests/preparation.json", report)
        return report
    models_cache, rows = {}, []
    # Generate all people in each selected scene for independent inter-person body rasterization.
    scene_bodies = {}
    for source in grouped:
        if source["recording_id"] in {r["recording_id"] for r in selected}:
            scene_bodies.setdefault(source["recording_id"], []).append(source)
    for source in selected:
        record = source["scene_record"]; count = int(record["frames"])
        intervals = [(s, min(s + length, count)) for s in range(0, max(1, count - length + 1), stride)]
        if count < length and not config.get("keep_short", True):
            continue
        with np.load(record["camera"], allow_pickle=False) as cameras:
            frame_ids_full = cameras["frame_ids"].copy()
        for start, stop in intervals:
            sources_to_generate = scene_bodies[source["recording_id"]] if mode == "oracle_body_raster" else [source]
            window = _bedlam_window_geometry(source, sources_to_generate, specs, mapping, start, stop, models_cache)
            ids, source_sparse = window["frame_ids"], window["source_sparse"]
            body_camera_meshes, sparse_camera, faces = window["full_camera_bodies"], window["sparse_camera"], window["faces"]
            camera_reference = window["camera_reference"]
            if mode == "oracle_body_raster":
                uv, visible = oracle_surface_observations(sparse_camera, body_camera_meshes, faces,
                                                         k_full[start:stop], sizes_full[start:stop], config)
                confidence = visible.astype(np.float32)
                observation_protocol = "oracle_body_only_surface_raster"
                detection_provenance = {"visibility": "body_only_mesh_depth_raster",
                                        "external_occluders_included": False}
            else:
                if source["clip_id"] not in detections:
                    raise MissingBodyResources("Detector observations absent for " + source["clip_id"])
                detection = detections[source["clip_id"]]
                if not detection.get("reliability_verified") or not detection.get("extraction_provenance"):
                    raise ValueError("Detector observations require independent reliability and frozen extractor provenance")
                detection_path = _dataset_path(paths, detection["path"])
                if sha256_file(detection_path) != detection["sha256"]:
                    raise ValueError("Detector observation file checksum differs")
                with np.load(detection_path, allow_pickle=False) as arrays:
                    if not np.array_equal(arrays["frame_ids"], frame_ids_full):
                        raise ValueError("Detector source frame_ids differ from video/camera")
                    uv, confidence, visible = (arrays[x][start:stop] for x in ("uv", "confidence", "reliable_visible"))
                if uv.shape != (len(ids), 595, 2):
                    raise ValueError("Detector observations require the declared 595-point topology")
                observation_protocol = "detector_video"
                detection_provenance = detection["extraction_provenance"]
            clip_id = source["clip_id"] + f"/f{start:06d}"
            filename = clip_id.replace("/", "--")
            metadata = dict(topology, units="m", world_reference="clip_first_camera",
                            camera_source="benchmark_annotation", body_parts=parts,
                            timestamps_verified=True,
                            reliability_source=("body_only_mesh_depth_raster" if mode == "oracle_body_raster"
                                                else detections[source["clip_id"]].get("reliability_source", "frozen_detector_independent_screen")),
                            reliability_is_diagnostic=mode == "oracle_body_raster",
                            observation_protocol=observation_protocol, diagnostic_only=False,
                            extraction_provenance=detection_provenance,
                            body_parts_path=str(output / "metadata/body_parts.json"))
            obs = ObservationBundle(
                clip_id, source["person_id"], source["source_group"],
                torch.as_tensor(uv, dtype=torch.float32), torch.as_tensor(confidence, dtype=torch.float32),
                torch.as_tensor(visible, dtype=torch.bool), torch.as_tensor(window["K"], dtype=torch.float32),
                torch.as_tensor(camera_reference, dtype=torch.float32),
                torch.as_tensor(window["image_size"], dtype=torch.float32),
                torch.as_tensor(window["timestamps"], dtype=torch.float64),
                torch.as_tensor(ids, dtype=torch.int64), torch.ones(len(ids), dtype=torch.bool),
                weights, joint_regressor=regressor,
                rgb_paths=tuple(str(record["video"]) + "#frame=" + str(int(i)) for i in ids), metadata=metadata,
            ).validate()
            labels = _bedlam_window_labels(window, regressor, weights)
            observation_path, label_path = output / "observations" / (filename + ".npz"), output / "labels" / (filename + ".npz")
            save_observation_bundle(obs, observation_path); save_motion_labels(labels, label_path, obs.frame_ids)
            rows.append({
                **{k: source[k] for k in ("dataset", "source_motion_id", "recording_id", "person_group_id",
                                          "person_id", "camera_group_id", "source_group", "split")},
                "clip_id": clip_id, "observations": str(observation_path), "labels": str(label_path),
                "observations_sha256": sha256_file(observation_path), "labels_sha256": sha256_file(label_path),
                "projection_review_verified": True, "projection_review_sha256": review["sha256"],
                "training_ready": mode == "detector", "ideal_observation_ready": mode == "oracle_body_raster",
                "diagnostic_only": False, "observation_protocol": observation_protocol,
                "frame_count": len(ids), "num_points": 595, "motion_sha256": source["motion_sha256"],
            })
    write_jsonl(output / "manifests/clips.jsonl", rows)
    report.update(manifest=str(output / "manifests/clips.jsonl"), clips=len(rows), exit_code=0,
                  training_ready=bool(rows) and mode == "detector", ideal_observation_ready=mode == "oracle_body_raster")
    _json(output / "manifests/preparation.json", report)
    return report


def prepare_oracle_projection_diagnostic(config, paths):
    """Execute the real conversion with explicitly oracle, nontraining inputs.

    Uses the same geometry/label helpers as formal preparation. This mode never
    approves formal projection evidence or creates train/dev source splits.
    """
    from motionttt.data.manifests import connected_source_groups
    output = _dataset_path(paths, config.get("output_dir", "BEDLAM/diagnostics/oracle_projection_v1"))
    if not output.is_relative_to(paths.dataset_root / "BEDLAM/diagnostics"):
        raise ValueError("Oracle diagnostics must stay in the separate BEDLAM/diagnostics directory")
    if config.get("preflight_only"):
        raise ValueError("Use formal --preflight for readiness; oracle diagnostic mode executes a small real conversion")
    manifest = output / "manifests/clips.jsonl"
    if manifest.exists():
        raise FileExistsError("Preserve completed oracle diagnostics; choose a new output directory")
    if config.get("model_version") != "1.1":
        raise ValueError("Declare expected SMPL-X model version 1.1; source identity is recorded separately")
    sources = bedlam_source_records(config, paths)
    groups = connected_source_groups(sources)
    model_root = _asset_path(paths, config["model_root"])
    specs = {g: inspect_model(g, p) for g, p in find_gendered_models(model_root).items()}
    source_path = model_root / "source.json"
    model_source = json.loads(source_path.read_text()) if source_path.is_file() else {}
    provenance = {
        "model_version_declared": config["model_version"],
        "model_version_independently_verified": bool(model_source.get("official_version_verified", False)),
        "model_source_manifest_sha256": sha256_file(source_path) if source_path.is_file() else None,
        "body_models_sha256": {g: sha256_file(spec.path) for g, spec in specs.items()},
        "model_source": {key: model_source.get(key) for key in (
            "source_type", "mirror_repo", "mirror_revision", "official_version_verified",
            "official_file_identity_verified", "version_note")},
    }
    mapping, regressor, weights, parts, topology = load_topology(config, paths, output)
    topology.update(provenance)
    _json(output / "metadata/topology_provenance.json", topology)
    sequence = config.get("sequence", "seq_000000")
    selected = []
    for gender in config.get("diagnostic_genders", ["male", "female"]):
        matches = [(i, row) for i, row in enumerate(sources)
                   if row["gender"] == gender and row["scene_record"]["sequence"] == sequence]
        if not matches:
            raise ValueError("No matching diagnostic person for " + gender)
        selected.append(matches[0])
    if not 1 <= len(selected) <= 2:
        raise ValueError("Oracle diagnostic mode supports only 1..2 explicit male/female clips")
    start = int(config.get("start_frame", 39))
    length = int(config.get("clip_length", 8))
    if not 4 <= length <= 24 or start < 0:
        raise ValueError("Oracle diagnostic needs 4..24 real contiguous frames and nonnegative start")
    model_cache, rows, counts = {}, [], []
    for source_index, source in selected:
        stop = start + length
        scene_sources = [row for row in sources if row["recording_id"] == source["recording_id"]]
        window = _bedlam_window_geometry(source, scene_sources, specs, mapping, start, stop, model_cache)
        uv, visible = oracle_surface_observations(
            window["sparse_camera"], window["full_camera_bodies"], window["faces"],
            window["K"], window["image_size"], config)
        labels = _bedlam_window_labels(window, regressor, weights)
        ids = window["frame_ids"]
        clip_id = source["clip_id"] + f"/oracle-diagnostic-f{start:06d}"
        metadata = dict(topology, diagnostic_only=True, dataset="BEDLAM_oracle_projection_diagnostic",
                        protocol="oracle_projection_diagnostic", observation_protocol="oracle_body_only_projection",
                        timestamps_verified=True, reliability_source="body_only_mesh_depth_raster",
                        reliability_is_diagnostic=True, external_occluders_included=False,
                        visibility_is_only_body_mesh=True, world_reference="clip_first_camera", units="m",
                        camera_source="benchmark_annotation", optimization_debug_ready=False,
                        body_parts_path=str(paths.asset("topology/declared_body_parts.json")))
        obs = ObservationBundle(
            clip_id, source["person_id"], groups[source_index],
            torch.as_tensor(uv, dtype=torch.float32), torch.as_tensor(visible, dtype=torch.float32),
            torch.as_tensor(visible, dtype=torch.bool), torch.as_tensor(window["K"], dtype=torch.float32),
            torch.as_tensor(window["camera_reference"], dtype=torch.float32),
            torch.as_tensor(window["image_size"], dtype=torch.float32),
            torch.as_tensor(window["timestamps"], dtype=torch.float64),
            torch.as_tensor(ids, dtype=torch.int64), torch.ones(length, dtype=torch.bool), weights,
            joint_regressor=regressor,
            rgb_paths=tuple(str(source["scene_record"]["video"]) + "#frame=" + str(int(i)) for i in ids),
            metadata=metadata).validate()
        stem = clip_id.replace("/", "--")
        op, lp = output / "observations" / (stem + ".npz"), output / "labels" / (stem + ".npz")
        save_observation_bundle(obs, op); save_motion_labels(labels, lp, obs.frame_ids)
        rows.append({
            **{key: source[key] for key in ("source_motion_id", "recording_id", "person_group_id",
                                           "person_id", "camera_group_id", "gender")},
            "dataset": "BEDLAM_oracle_projection_diagnostic", "clip_id": clip_id,
            "source_group": groups[source_index], "split": "unassigned", "diagnostic_only": True,
            "training_ready": False, "optimization_debug_ready": False,
            "ideal_observation_ready": False, "projection_review_verified": False,
            "observation_protocol": "oracle_body_only_projection",
            "observations": str(op), "labels": str(lp), "observations_sha256": sha256_file(op),
            "labels_sha256": sha256_file(lp), "frame_count": length, "num_points": 595,
        })
        counts.append({"clip_id": clip_id, "gender": source["gender"], "frame_ids": ids.tolist(),
                       "timestamps_seconds": window["timestamps"].tolist(),
                       "visible_surface_fraction": float(visible.mean()),
                       "visible_points_per_frame": visible.sum(-1).tolist()})
    write_jsonl(manifest, rows)
    report = {
        "mode": "oracle_projection_diagnostic", "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest), "clips": len(rows), "device": "cpu",
        "source_groups": len(set(groups.values())), "split": "unassigned",
        "shared_formal_conversion_helpers": ["_bedlam_window_geometry", "_bedlam_window_labels"],
        "diagnostic_only": True, "training_ready": False, "optimization_debug_ready": False,
        "GT_projection_is_oracle_not_detector": True, "external_occluders_included": False,
        "projection_review_verified": False, "model_provenance": provenance,
        "checks": counts, "method_benefit_evidence": False, "exit_code": 0,
        "config_hash": canonical_hash(config),
    }
    _json(output / "manifests/preparation.json", report)
    report_asset = _asset_path(paths, config.get("report_path", "diagnostics/oracle_projection_preparation_checks.json"))
    _json(report_asset, report)
    return report
