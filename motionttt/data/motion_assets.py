"""Selective, safe ingestion of official BEDLAM SMPL-X motion resources.

This step establishes numeric motion-asset readiness, not projection or training
readiness. No body model is instantiated and no external file is downloaded.
"""
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import hashlib
import io
import json
import os
import stat
import zipfile

import numpy as np

from motionttt.data.scene_geometry import body_motion_reference, source_motion_indices

PRIMARY_SCHEMA_COMMIT = "f1828fd7b13c352020ba3e908da192564eee07e5"
PRIMARY_SCHEMA_SOURCE = f"https://github.com/pixelite1201/BEDLAM/blob/{PRIMARY_SCHEMA_COMMIT}/data_processing/df_full_body.py"
RENDER_SOURCE_COMMIT = "82d6c67a0f33d73f0cc73d28b3c063824047718c"
RENDER_SHAPE_CAPACITY_SOURCE = f"https://github.com/PerceivingSystems/bedlam_render/blob/{RENDER_SOURCE_COMMIT}/blender/smplx_anim_to_alembic/README.md"
MAX_SHAPE_COMPONENTS = 300
OFFICIAL_DOWNLOAD_SOURCE = "https://bedlam.is.tue.mpg.de/index.html#data"
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_SELECTED_BYTES = 2 * 1024 * 1024 * 1024
FPS_KEYS = ("mocap_frame_rate", "mocap_framerate", "fps", "frame_rate")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def safe_zip_path(info):
    """Reject paths, symlinks, encryption, and special file types before access."""
    name = info.filename
    relative = PurePosixPath(name)
    if (not name or "\x00" in name or "\\" in name or relative.is_absolute()
            or ".." in relative.parts or ":" in name):
        raise ValueError(f"Unsafe ZIP path: {name!r}")
    mode = info.external_attr >> 16
    file_type = stat.S_IFMT(mode)
    if stat.S_ISLNK(mode) or file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
        raise ValueError(f"Unsupported ZIP file type: {name!r}")
    if info.flag_bits & 1:
        raise ValueError(f"Encrypted ZIP member: {name!r}")
    return relative


def requirements(dataset, scene_limit):
    manifest = dataset / "manifests/sequences.jsonl"
    scenes = sorted((json.loads(line) for line in manifest.read_text().splitlines()
                     if line.strip()), key=lambda item: item["sequence"])
    if scene_limit is not None:
        scenes = scenes[:scene_limit]
    if not scenes:
        raise ValueError("No prepared RGB scene records")
    instances = []
    required = defaultdict(list)
    for record in scenes:
        scene_path = Path(record["scene"])
        scene_path.resolve().relative_to(dataset.resolve())
        scene = json.loads(scene_path.read_text())
        if int(record["frames"]) != int(scene["declared_frames"]):
            raise ValueError("Decoded video length differs from scene declaration")
        if not np.isclose(float(record["fps"]), 30.0, atol=1e-6):
            raise ValueError("This ingestion protocol expects verified 30 FPS RGB")
        for row in scene["bodies"]:
            reference = body_motion_reference(row)
            subject, motion, start = reference.subject, reference.motion_id, reference.start_frame
            relative = str(reference.relative_path)
            instance = {
                "sequence": record["sequence"],
                "body": row["Body"],
                "body_index": row["Index"],
                "subject": subject,
                "motion": motion,
                "relative_motion_path": relative,
                "start_frame": start,
                "stop_frame_exclusive": start + int(record["frames"]),
                "video_frames": int(record["frames"]),
                "video_fps": float(record["fps"]),
                "frame_mapping": "motion_frame_id = scene_frame_id + start_frame",
                "split": "diagnostic_only",
            }
            instances.append(instance)
            required[relative].append(instance)
    return scenes, instances, required


def member_index(archive, required, max_selected_bytes=MAX_SELECTED_BYTES):
    """Accept direct subject/motion or original moving_body_para layout."""
    candidates = defaultdict(list)
    names = set()
    for info in archive.infolist():
        relative = safe_zip_path(info)
        if info.filename in names:
            raise ValueError("Duplicate archive path")
        names.add(info.filename)
        parts = relative.parts
        if info.is_dir() or len(parts) < 3 or parts[-1] != "motion_seq.npz":
            continue
        if len(parts) >= 4 and parts[-3] == "moving_body_para":
            key = f"{parts[-4]}/{parts[-2]}/motion_seq.npz"
        else:
            key = "/".join(parts[-3:])
        if key in required:
            if info.file_size > MAX_MEMBER_BYTES:
                raise ValueError("Selected motion member exceeds 64 MiB bound")
            candidates[key].append(info)
    ambiguous = [key for key, members in candidates.items() if len(members) > 1]
    if ambiguous:
        raise ValueError("Ambiguous motion matches: " + ", ".join(ambiguous[:5]))
    selected = {key: members[0] for key, members in candidates.items()}
    if sum(info.file_size for info in selected.values()) > max_selected_bytes:
        raise ValueError("Selected motion files exceed configured byte bound")
    return selected


def scalar_string(value, name):
    array = np.asarray(value)
    if array.size != 1 or array.dtype.kind not in ("U", "S"):
        raise ValueError(f"{name} must be a safe scalar string")
    value = array.reshape(-1)[0]
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def numeric(array, name):
    array = np.asarray(array)
    if array.dtype.kind not in ("f", "i", "u") or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite numeric values")
    return array


def inspect_motion(payload, instances):
    # Check every inner NPY member CRC. np.load disables Python object unpickling.
    with zipfile.ZipFile(io.BytesIO(payload)) as inner:
        if any(safe_zip_path(info).suffix != ".npy" for info in inner.infolist()):
            raise ValueError("Unexpected NPZ member type")
        if sum(info.file_size for info in inner.infolist()) > MAX_MEMBER_BYTES:
            raise ValueError("Expanded NPZ exceeds 64 MiB bound")
        broken = inner.testzip()
        if broken:
            raise ValueError("NPZ internal CRC failure")
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        keys = sorted(data.files)
        missing = sorted(set(("poses", "trans", "betas", "gender")) - set(keys))
        if missing:
            raise ValueError("Missing numeric motion schema fields: " + ", ".join(missing))
        poses = numeric(data["poses"], "poses")
        translation = numeric(data["trans"], "trans")
        betas = numeric(data["betas"], "betas")
        if poses.ndim != 2 or poses.shape[0] <= 0 or poses.shape[1] != 165:
            raise ValueError("Expected SMPL-X poses shape [T,165]")
        frames = int(poses.shape[0])
        if translation.shape != (frames, 3):
            raise ValueError("Expected trans shape [T,3] with matching T")
        # The official rendering workflow requires the 300-component SMPL-X
        # model. Training-script defaults do not determine stored motion width.
        # Preserve the full vector; matching-model capacity is a later gate.
        if not (betas.ndim == 1 or (betas.ndim == 2 and betas.shape[0] in (1, frames))):
            raise ValueError("Expected constant or per-frame betas")
        if not 1 <= betas.shape[-1] <= MAX_SHAPE_COMPONENTS:
            raise ValueError("Expected a nonempty shape vector with at most 300 components")
        gender = scalar_string(data["gender"], "gender").strip().lower()
        if gender not in ("male", "female", "neutral"):
            raise ValueError("Unsupported model gender")
        subject_gender = scalar_string(data["gender_sub"], "gender_sub") if "gender_sub" in keys else None
        recorded_fps = {}
        for key in FPS_KEYS:
            if key in keys:
                value = numeric(data[key], key)
                if value.size != 1 or float(value.reshape(-1)[0]) <= 0:
                    raise ValueError(f"Invalid {key}")
                recorded_fps[key] = float(value.reshape(-1)[0])
        if recorded_fps and any(not np.isclose(value, 30.0, atol=1e-6)
                                for value in recorded_fps.values()):
            raise ValueError("Recorded motion FPS conflicts with verified 30 FPS rendering")
        required_stop = max(instance["stop_frame_exclusive"] for instance in instances)
        for instance in instances:
            source_motion_indices(np.arange(instance["video_frames"], dtype=np.int64),
                                  instance["start_frame"], frames)
        global_ori_summary = None
        if "global_ori" in keys:
            global_ori = numeric(data["global_ori"], "global_ori")
            if global_ori.shape != (frames, 3):
                raise ValueError("Expected optional global_ori shape [T,3]")
            global_ori_summary = {
                "shape": list(global_ori.shape),
                "dtype": str(global_ori.dtype),
                "finite": True,
                "max_abs_difference_from_poses_global_orient":
                    float(np.max(np.abs(global_ori - poses[:, :3]))),
                "difference_is_diagnostic_only": True,
                "pose_source_for_geometry": "poses[:, :3]",
            }
        # Preserve original source descriptors for later source-level splitting.
        # Different characters can reuse one mocap: folder identity is not a
        # verified independent motion-source identity. Never enable pickle.
        motion_info_values = None
        motion_info_status = "absent"
        if "motion_info" in keys:
            try:
                motion_info = data["motion_info"]
                if motion_info.dtype.kind in ("U", "S") and motion_info.size <= 1024:
                    motion_info_values = [
                        value.decode("utf-8") if isinstance(value, bytes) else str(value)
                        for value in motion_info.reshape(-1)
                    ]
                    motion_info_status = "safe string array retained without interpretation"
                else:
                    motion_info_status = "unsupported metadata dtype or size; retained only in original NPZ"
            except ValueError:
                motion_info_status = "object metadata retained; pickle deserialization disabled"
        return {
            "npz_keys": keys,
            "shapes": {"poses": list(poses.shape), "trans": list(translation.shape),
                       "betas": list(betas.shape)},
            "dtypes": {"poses": str(poses.dtype), "trans": str(translation.dtype),
                       "betas": str(betas.dtype)},
            "frames": frames,
            "pose_layout": "SMPL-X axis-angle: global 0:3, body 3:66, face 66:75, hands 75:165",
            "gender": gender,
            "required_shape_component_count": int(betas.shape[-1]),
            "requires_matching_model_shape_capacity": True,
            "matching_model_shape_capacity_verified": False,
            "shape_parameters_truncated": False,
            "gender_sub": subject_gender,
            "motion_fps_recorded": recorded_fps or None,
            "indexing_protocol_fps": 30.0,
            "fps_provenance": "NPZ field" if recorded_fps else "external verified 30 FPS rendering protocol; not stored motion FPS",
            "max_required_stop_frame_exclusive": required_stop,
            "start_frame_bounds_passed": True,
            "numeric_fields_finite": True,
            "npz_internal_crc_passed": True,
            "motion_info_present": "motion_info" in keys,
            "motion_info": motion_info_values,
            "motion_info_status": motion_info_status,
            "motion_info_deserialized": False,
            "motion_source_group_verified": False,
            "global_ori_diagnostic": global_ori_summary,
        }


def ingest_motion_archive(paths, archive_path, scene_limit=None, inspect_only=False,
                          max_selected_bytes=MAX_SELECTED_BYTES):
    dataset = paths.dataset("BEDLAM")
    archive_path = Path(archive_path).resolve()
    archive_path.relative_to((dataset / "raw/motions").resolve())
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "archive": str(archive_path),
        "inspect_only": inspect_only,
        "scene_limit": scene_limit,
        "archive_available": archive_path.is_file(),
        "motion_assets_ready": False,
        "training_ready": False,
        "camera_extrinsic_conversion_verified": False,
        "rgb_to_body_projection_verified": False,
        "official_source": OFFICIAL_DOWNLOAD_SOURCE,
        "schema_source": PRIMARY_SCHEMA_SOURCE,
        "schema_source_commit": PRIMARY_SCHEMA_COMMIT,
        "render_shape_capacity_source": RENDER_SHAPE_CAPACITY_SOURCE,
        "render_source_commit": RENDER_SOURCE_COMMIT,
        "missing_resources": [], "invalid_resources": [],
        "crc_scope": "all selected outer motion members and every inner NPZ member; unselected payloads not streamed",
    }
    resources = []
    instances = []
    try:
        scenes, instances, required = requirements(dataset, scene_limit)
        report.update(scenes_selected=len(scenes), body_instances_selected=len(instances),
                      unique_motions_required=len(required))
        if not archive_path.is_file():
            report["missing_resources"] = sorted(required)
            report["failure"] = "Official motion archive is not present"
        else:
            archive_sha = sha256_file(archive_path)
            report.update(archive_bytes=archive_path.stat().st_size, archive_sha256=archive_sha)
            with zipfile.ZipFile(archive_path) as archive:
                selected = member_index(archive, required, max_selected_bytes)
                report["all_archive_paths_safe"] = True
                report["missing_resources"] = sorted(set(required) - set(selected))
                for key, info in sorted(selected.items()):
                    try:
                        payload = archive.read(info)  # zipfile checks outer CRC on complete read.
                        summary = inspect_motion(payload, required[key])
                        target = dataset / "raw/motions/selected" / key
                        target.resolve().relative_to((dataset / "raw/motions/selected").resolve())
                        digest = hashlib.sha256(payload).hexdigest()
                        if not inspect_only:
                            target.parent.mkdir(parents=True, exist_ok=True)
                            temporary = target.with_name(target.name + ".tmp")
                            temporary.write_bytes(payload)
                            os.replace(temporary, target)
                        resources.append({
                            "relative_motion_path": key,
                            "archive_member": info.filename,
                            "archive_member_crc32": f"{info.CRC:08x}",
                            "selected_outer_crc_passed": True,
                            "bytes": len(payload), "sha256": digest,
                            "local_path": str(target) if not inspect_only else None,
                            "materialized": not inspect_only,
                            "instance_count": len(required[key]),
                            **summary,
                        })
                    except (ValueError, OSError, zipfile.BadZipFile, KeyError, IndexError) as error:
                        report["invalid_resources"].append({"relative_motion_path": key,
                                                            "reason": str(error)})
            report["motion_assets_ready"] = not report["missing_resources"] and not report["invalid_resources"]
            report["motion_assets_materialized"] = report["motion_assets_ready"] and not inspect_only
    except (ValueError, OSError, zipfile.BadZipFile, KeyError, IndexError) as error:
        report["failure"] = str(error)
    report["motion_files_validated"] = len(resources)
    report["body_model_instantiation_verified"] = False
    report["manifest"] = str(dataset / "manifests/motion_resources.json")
    report["diagnostic"] = str(paths.asset("diagnostics/motion_asset_checks.json"))
    write_json(dataset / "manifests/motion_resources.json", {
        "archive": {"path": str(archive_path), "sha256": report.get("archive_sha256"),
                    "bytes": report.get("archive_bytes"), "official_source": OFFICIAL_DOWNLOAD_SOURCE},
        "protocol": report, "resources": resources, "instances": instances,
    })
    write_json(paths.asset("diagnostics/motion_asset_checks.json"), report)
    return report
