"""Prepare diagnostic observations; released test data never becomes training data."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import torch

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def prepare_released_clips(paths, sources=3, clips_per_source=4, length=120):
    upstream = paths.external_backbone_root
    source_root = upstream / "data/processed/rich_features"
    labels_path = source_root / "rich_test_labels.pt"
    labels = torch.load(labels_path, map_location="cpu", weights_only=False)
    output = paths.dataset("MotionTTT-diagnostics/released_rich")
    for directory in ["raw/features", "raw/labels", "processed/observations", "processed/labels", "manifests"]:
        (output / directory).mkdir(parents=True, exist_ok=True)
    rows, chosen_groups, resources = [], set(), []
    for key, annotation in labels.items():
        group = key.rsplit("/", 1)[0]
        frames = annotation["frame_id"].cpu().numpy()
        source = source_root / "labels_lod6" / (key.replace("/", "-") + ".pt")
        if group in chosen_groups or len(frames) < length * clips_per_source or not source.exists():
            continue
        data = torch.load(source, map_location="cpu", weights_only=False)
        n = len(data["lo6d_mesh2d"])
        if n != len(frames) or not np.all(np.diff(frames) == 1):
            raise ValueError(f"Frame correspondence failed: {key}")
        for value in annotation["gt_smplx_params"].values():
            if len(value) != n or not torch.isfinite(value).all():
                raise ValueError(f"Invalid raw motion labels: {key}")
        snapshot = output / "raw/features" / source.name
        if not snapshot.exists():
            shutil.copy2(source, snapshot)
        source_hash = sha256_file(snapshot)
        raw_label = output / "raw/labels" / (source.stem + ".npz")
        np.savez_compressed(raw_label, frame_ids=frames, gender=str(annotation["gender"]),
                            **{k:v.cpu().numpy() for k,v in annotation["gt_smplx_params"].items()})
        resources.append({"path":str(snapshot), "sha256":source_hash,
                          "upstream_path":str(source), "source_group":group,
                          "label_path":str(raw_label), "label_sha256":sha256_file(raw_label)})
        for i in range(clips_per_source):
            start, stop = i * length, (i + 1) * length
            clip_id = source.stem + f"-f{int(frames[start]):06d}"
            def tensor_array(name):
                value = data[name].detach().cpu().numpy()
                return value[start:stop] if len(value.shape) and value.shape[0] == n else value
            fields = {name:tensor_array(name) for name in ["lo6d_mesh2d","features","cam_k","cam_ext","bboxes","vitpose"]}
            fields["frame_ids"] = frames[start:stop]
            fields["frame_valid"] = np.ones(length, dtype=bool)
            for name, value in fields.items():
                if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
                    raise ValueError(f"Nonfinite observations: {clip_id}/{name}")
            obs_path = output / "processed/observations" / (clip_id + ".npz")
            label_path = output / "processed/labels" / (clip_id + ".npz")
            np.savez_compressed(obs_path, **fields)
            np.savez_compressed(label_path, frame_ids=frames[start:stop], gender=str(annotation["gender"]),
                                **{k:v[start:stop].cpu().numpy() for k,v in annotation["gt_smplx_params"].items()})
            rows.append({"clip_id":clip_id, "source_group":group, "source_key":key,
                         "split":"diagnostic_only", "frames":length,
                         "observations":str(obs_path), "labels":str(label_path),
                         "observation_sha256":sha256_file(obs_path), "label_sha256":sha256_file(label_path),
                         "has_rgb":False, "timestamps_verified":False,
                         "has_raw_smplx_parameters":True, "has_verified_mesh_labels":False,
                         "source_sha256":source_hash})
        chosen_groups.add(group)
        if len(chosen_groups) == sources:
            break
    if len(chosen_groups) != sources:
        raise RuntimeError("Insufficient distinct diagnostic source groups")
    manifest = output / "manifests/clips.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    (output / "manifests/resources.json").write_text(json.dumps(resources, indent=2))
    return {"clips":len(rows), "source_groups":len(chosen_groups), "manifest":str(manifest),
            "training_ready":False, "limitations":["RGB missing", "FPS not verified",
              "Correct gender-specific body models required for mesh labels"]}

def load_observations(row):
    with np.load(row["observations"], allow_pickle=False) as arrays:
        return {k:arrays[k].copy() for k in arrays.files}
