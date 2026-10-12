"""NPZ serialization and explicit observation/label-separated clip loading."""
from dataclasses import fields
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from motionttt.contracts import ObservationBundle, MotionLabels
from motionttt.paths import rebase_dataset_references
from motionttt.data.manifests import read_jsonl, sha256_file, verify_disjoint_sources

OBSERVATION_ARRAYS = (
    "uv", "confidence", "reliable_visible", "K", "T_camera_from_world", "image_size",
    "timestamps", "frame_ids", "frame_valid", "root_weights", "features", "joint_regressor", "feature_allowed",
)
LABEL_ARRAYS = ("mesh_world", "label_valid", "root_world", "root_valid",
                "joints_world", "joint_valid")
FORBIDDEN_OBSERVATION_KEYS = set(LABEL_ARRAYS) | {
    "labels", "mesh_world_gt", "joints_world_gt", "root_world_gt", "ground_truth",
}


def _assert_no_labels(metadata):
    if isinstance(metadata, dict):
        if FORBIDDEN_OBSERVATION_KEYS.intersection(metadata):
            raise ValueError("Observation metadata carries label fields")
        for value in metadata.values():
            _assert_no_labels(value)
    elif isinstance(metadata, (list, tuple)):
        for value in metadata:
            _assert_no_labels(value)


def _save_npz(path, arrays, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError("Refusing to replace a prepared data file: " + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)
    return path


def save_observation_bundle(observations, path, overwrite=False):
    observations.validate()
    _assert_no_labels(observations.metadata)
    arrays = {name: getattr(observations, name).detach().cpu().numpy()
              for name in OBSERVATION_ARRAYS if getattr(observations, name) is not None}
    arrays.update({
        "clip_id": np.asarray(observations.clip_id),
        "person_id": np.asarray(observations.person_id),
        "source_group": np.asarray(observations.source_group),
        "rgb_paths": np.asarray(observations.rgb_paths, dtype=np.str_),
        "metadata_json": np.asarray(json.dumps(observations.metadata or {}, sort_keys=True)),
        "schema_version": np.asarray("observation_bundle_v1"),
    })
    return _save_npz(path, arrays, overwrite)


def load_observation_bundle(path):
    with np.load(path, allow_pickle=False) as arrays:
        if str(arrays["schema_version"].item()) != "observation_bundle_v1":
            raise ValueError("Unsupported observation NPZ schema")
        if FORBIDDEN_OBSERVATION_KEYS.intersection(arrays.files):
            raise ValueError("A label array is present in the observation file")
        values = {name: torch.from_numpy(arrays[name].copy()) if name in arrays else None
                  for name in OBSERVATION_ARRAYS}
        values.update({
            name: str(arrays[name].item()) for name in ("clip_id", "person_id", "source_group")
        })
        values["rgb_paths"] = rebase_dataset_references(tuple(str(x) for x in arrays["rgb_paths"].tolist()))
        values["metadata"] = rebase_dataset_references(json.loads(str(arrays["metadata_json"].item())))
    _assert_no_labels(values["metadata"])
    return ObservationBundle(**values).validate()


def save_motion_labels(labels, path, frame_ids=None, overwrite=False):
    labels.validate()
    arrays = {name: getattr(labels, name).detach().cpu().numpy()
              for name in LABEL_ARRAYS if getattr(labels, name) is not None}
    arrays["schema_version"] = np.asarray("motion_labels_v1")
    if frame_ids is not None:
        ids = frame_ids.detach().cpu().numpy() if isinstance(frame_ids, torch.Tensor) else np.asarray(frame_ids)
        if ids.shape != (len(labels.mesh_world),):
            raise ValueError("Label frame_ids must align with the label time dimension")
        arrays["frame_ids"] = ids
    return _save_npz(path, arrays, overwrite)


def load_motion_labels(path, expected_frame_ids=None):
    with np.load(path, allow_pickle=False) as arrays:
        if str(arrays["schema_version"].item()) != "motion_labels_v1":
            raise ValueError("Unsupported label NPZ schema")
        if expected_frame_ids is not None:
            ids = (expected_frame_ids.detach().cpu().numpy() if isinstance(expected_frame_ids, torch.Tensor)
                   else np.asarray(expected_frame_ids))
            if "frame_ids" not in arrays or not np.array_equal(ids, arrays["frame_ids"]):
                raise ValueError("Label and observation frame identities disagree")
        values = {name: torch.from_numpy(arrays[name].copy()) if name in arrays else None
                  for name in LABEL_ARRAYS}
    return MotionLabels(**values).validate()


class ClipDataset(Dataset):
    """Return (observations, offline_labels_or_none, manifest_record).

    Diagnostic optimizer runs require explicit allowance and synthetic_debug
    provenance. Released RICH test data is never permitted as training input.
    """
    def __init__(self, manifest, split=None, load_labels=True, allow_diagnostic=False,
                 verify_hashes=True, allow_oracle=False):
        self.manifest = Path(manifest)
        all_rows = read_jsonl(self.manifest)
        required = {"clip_id", "source_group", "split", "observations", "labels",
                    "observations_sha256", "labels_sha256"}
        if any(not required.issubset(row) for row in all_rows):
            raise ValueError("Manifest contains source metadata rather than complete prepared clips")
        verify_disjoint_sources(all_rows)
        self.records = [row for row in all_rows if split is None or row["split"] == split]
        if not self.records:
            raise ValueError("No prepared clips match the requested split")
        self.load_labels = load_labels
        self.verify_hashes = verify_hashes
        for row in self.records:
            diagnostic = bool(row.get("diagnostic_only"))
            dataset = str(row.get("dataset", "")).lower()
            if row["split"] == "train" and dataset in ("rich", "released_rich"):
                raise ValueError("RICH evaluation/diagnostic records cannot be used for training")
            if diagnostic and not allow_diagnostic:
                raise ValueError("Diagnostic data requires allow_diagnostic=True")
            if row["split"] == "train" and diagnostic and dataset != "synthetic_debug":
                raise ValueError("Only synthetic_debug may perform diagnostic optimizer steps")
            oracle_allowed = (allow_oracle and row.get("ideal_observation_ready", False)
                              and str(row.get("observation_protocol", "")).startswith("oracle_"))
            if row["split"] == "train" and not diagnostic and not row.get("training_ready", False) and not oracle_allowed:
                raise ValueError("Formal training requires reviewed records; oracle studies need explicit allow_oracle=True")
            if not diagnostic and not row.get("projection_review_verified", False):
                raise ValueError("Formal prepared data needs matching projection review evidence")
            if Path(row["observations"]).resolve() == Path(row["labels"]).resolve():
                raise ValueError("Observation and label files must be separate")

    @property
    def rows(self):
        return self.records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        if self.verify_hashes and sha256_file(row["observations"]) != row["observations_sha256"]:
            raise ValueError("Observation checksum differs from prepared manifest")
        observations = load_observation_bundle(row["observations"])
        if observations.clip_id != row["clip_id"] or observations.source_group != row["source_group"]:
            raise ValueError("Observation identity differs from prepared manifest")
        labels = None
        if self.load_labels:
            if self.verify_hashes and sha256_file(row["labels"]) != row["labels_sha256"]:
                raise ValueError("Label checksum differs from prepared manifest")
            labels = load_motion_labels(row["labels"], observations.frame_ids)
        return observations, labels, dict(row)
